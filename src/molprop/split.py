"""Label-independent assignment of connected components."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations


TARGETS = {"train": 70, "validation": 10, "test": 20}
SEED = 42


@dataclass(frozen=True)
class Molecule:
    id: str
    smiles: str
    identity: str
    scaffold: str
    logS: float


def digest_ids(ids, prefix=""):
    return sha256((prefix + "".join(f"{value}\n" for value in sorted(ids))).encode()).hexdigest()


def components(molecules):
    roots = list(range(len(molecules)))

    def root(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    for field in ("identity", "scaffold"):
        first = {}
        for index, molecule in enumerate(molecules):
            anchor = first.setdefault(getattr(molecule, field), index)
            roots[root(index)] = root(anchor)

    groups = {}
    for index, molecule in enumerate(molecules):
        groups.setdefault(root(index), []).append(molecule)
    return groups.values()


def assign(molecules):
    ranked = []
    for group in components(molecules):
        ids = [molecule.id for molecule in group]
        ranked.append((-len(group), digest_ids(ids, f"{SEED}\n"), digest_ids(ids), group))
    folds = {fold: [] for fold in TARGETS}
    for _, _, component_id, group in sorted(ranked, key=lambda entry: entry[:3]):
        # Integer arithmetic expresses deficits in hundredths of a molecule.
        fold = max(folds, key=lambda name: TARGETS[name] * len(molecules) - 100 * len(folds[name]))
        folds[fold].extend((molecule, component_id) for molecule in group)
    for members in folds.values():
        members.sort(key=lambda member: member[0].id)
    return folds


def check_overlap(folds):
    keys = {
        name: {
            "canonical_identity": {m.smiles for m, _ in members},
            "split_identity": {m.identity for m, _ in members},
            "scaffold_topology": {m.scaffold for m, _ in members},
            "component": {component_id for _, component_id in members},
        }
        for name, members in folds.items()
    }
    return {
        f"{left}/{right}": {
            field: len(keys[left][field] & keys[right][field]) for field in keys[left]
        }
        for left, right in combinations(folds, 2)
    }
