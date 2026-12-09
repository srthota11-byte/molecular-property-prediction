"""Structure-only feature recipe for baselines and inference."""

from dataclasses import dataclass

import numpy as np
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

from .structures import canonical, parse_smiles


DESCRIPTORS = (
    ("molecular_weight", Descriptors, "MolWt"),
    ("crippen_logp", Crippen, "MolLogP"),
    ("tpsa", rdMolDescriptors, "CalcTPSA"),
    ("hbd", rdMolDescriptors, "CalcNumHBD"),
    ("hba", rdMolDescriptors, "CalcNumHBA"),
    ("rotatable_bonds", rdMolDescriptors, "CalcNumRotatableBonds"),
    ("ring_count", rdMolDescriptors, "CalcNumRings"),
    ("fraction_csp3", rdMolDescriptors, "CalcFractionCSP3"),
)
N_DESCRIPTORS = len(DESCRIPTORS)
MORGAN = {"radius": 2, "fpSize": 2048, "includeChirality": True}
FEATURE_RECIPE = {
    "version": "1",
    "descriptors": [{"name": name, "function": f"{module.__name__}.{function}"}
                    for name, module, function in DESCRIPTORS],
    "morgan": {"function": "rdkit.Chem.rdFingerprintGenerator.GetMorganGenerator",
               "output": "GetFingerprintAsNumPy", **MORGAN},
    "combined_order": "descriptors in listed order, then fingerprint bits 0 through 2047",
}


@dataclass(frozen=True)
class Features:
    ids: tuple[str, ...]
    combined: np.ndarray

    @property
    def descriptors(self):
        return self.combined[:, :N_DESCRIPTORS]

    def nonfinite_counts(self):
        return dict(zip((name for name, _, _ in DESCRIPTORS),
                        (~np.isfinite(self.descriptors)).sum(axis=0).tolist(), strict=True))


def featurize(rows, *, include_morgan=True):
    """Compute rows in the order of the given (molecule ID, SMILES) pairs."""
    pairs = list(rows)
    width = N_DESCRIPTORS + MORGAN["fpSize"] if include_morgan else N_DESCRIPTORS
    combined = np.empty((len(pairs), width), dtype=np.float64)
    generator = rdFingerprintGenerator.GetMorganGenerator(**MORGAN) if include_morgan else None
    calculators = [getattr(module, function) for _, module, function in DESCRIPTORS]
    for index, (molecule_id, smiles) in enumerate(pairs):
        try:
            mol = parse_smiles(smiles)
            if mol is None or not mol.GetNumAtoms():
                raise ValueError("invalid SMILES")
            canonical_smiles = canonical(mol)
            if canonical_smiles != smiles:
                mol = parse_smiles(canonical_smiles)
            descriptors = np.asarray([calculate(mol) for calculate in calculators], dtype=float)
            if descriptors.shape != (N_DESCRIPTORS,):
                raise ValueError(f"invalid descriptor shape {descriptors.shape}")
            descriptors[~np.isfinite(descriptors)] = np.nan
            combined[index, :N_DESCRIPTORS] = descriptors
            if generator is not None:
                bits = generator.GetFingerprintAsNumPy(mol)
                if bits.shape != (MORGAN["fpSize"],) or not np.all((bits == 0) | (bits == 1)):
                    raise ValueError("invalid Morgan fingerprint shape or bit values")
                combined[index, N_DESCRIPTORS:] = bits
        except Exception as error:
            raise ValueError(f"{molecule_id}: feature computation failed ({error})") from error
    return Features(tuple(molecule_id for molecule_id, _ in pairs), combined)


def require_finite_training(descriptors):
    empty = ~np.isfinite(descriptors).any(axis=0)
    if empty.any():
        names = [name for (name, _, _), failed in zip(DESCRIPTORS, empty, strict=True) if failed]
        raise ValueError("No finite training values for " + ", ".join(names))
