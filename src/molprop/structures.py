"""Model input representation and split-only RDKit keys."""

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold


def parse_smiles(smiles):
    # Consume the field as a SMILES, so a trailing name or extension is invalid.
    params = Chem.SmilesParserParams()
    params.parseName = False
    params.allowCXSMILES = False
    with rdBase.BlockLogs():
        return Chem.MolFromSmiles(smiles, params) if smiles else None


def canonical(mol):
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def keys(smiles):
    mol = parse_smiles(smiles)
    if mol is None:
        raise ValueError("Could not parse canonical SMILES")
    achiral = Chem.Mol(mol)
    Chem.RemoveStereochemistry(achiral)
    for atom in achiral.GetAtoms():
        atom.SetIsotope(0)
    # Removing isotope labels can leave explicit former isotope hydrogens.
    achiral = Chem.RemoveHs(achiral)
    with rdBase.BlockLogs():
        parent = rdMolStandardize.ChargeParent(achiral)
        enumerator = rdMolStandardize.TautomerEnumerator()
        result = enumerator.Enumerate(parent)
    if result.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
        raise ValueError(f"Tautomer enumeration did not complete ({result.status})")
    tautomer = enumerator.PickCanonical(result)
    identity = Chem.MolToSmiles(tautomer, canonical=True, isomericSmiles=False)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if mol.GetRingInfo().NumRings():
        if not scaffold.GetNumAtoms():
            raise ValueError("Cyclic molecule has an empty Murcko scaffold")
        group = "cyclic:" + Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
    else:
        topology = MurckoScaffold.MakeScaffoldGeneric(mol)
        group = "acyclic:" + Chem.MolToSmiles(topology, canonical=True, isomericSmiles=False)
    if not identity or group.endswith(":"):
        raise ValueError("Empty split identity or scaffold/topology key")
    return identity, group
