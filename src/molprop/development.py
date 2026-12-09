"""Read and validate only the approved development inputs."""

import csv
import io
import json
import math
from dataclasses import dataclass

from .data import digest
from .split import digest_ids


DEVELOPMENT_FOLDS = ("train", "validation")
HEADER = ("id", "canonical_smiles", "logS")


@dataclass(frozen=True)
class Row:
    id: str
    smiles: str
    label: float


def checked_bytes(path, expected):
    contents = path.read_bytes()
    actual = digest(contents)
    if actual != expected:
        raise ValueError(f"{path.name} SHA-256 mismatch: expected {expected}, got {actual}")
    return contents


def read_fold(data, name, expected):
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), delimiter="\t", strict=True)
    if tuple(next(reader, ())) != HEADER:
        raise ValueError(f"{name} has an invalid TSV header")
    rows, ids = [], set()
    for index, fields in enumerate(reader, 1):
        if len(fields) != 3:
            raise ValueError(f"{name} row {index} has an invalid field count")
        molecule_id, smiles, target = fields
        if not molecule_id or any(char.isspace() for char in molecule_id) or molecule_id in ids:
            raise ValueError(f"{name} row {index} has a missing, malformed, or duplicate ID")
        try:
            value = float(target)
        except ValueError as error:
            raise ValueError(f"{name} {molecule_id}: invalid logS") from error
        if not math.isfinite(value):
            raise ValueError(f"{name} {molecule_id}: nonfinite logS")
        ids.add(molecule_id)
        rows.append(Row(molecule_id, smiles, value))
    if len(rows) != expected["rows"] or not rows:
        raise ValueError(f"{name} has {len(rows)} rows; expected {expected['rows']}")
    if digest_ids(ids) != expected["membership_sha256"]:
        raise ValueError(f"{name} membership SHA-256 mismatch")
    return rows


def load_development(directory, freeze):
    manifest = json.loads(checked_bytes(directory / "manifest.json", freeze["manifest_sha256"]))
    for field in ("preprocessing_version", "split_version", "seed"):
        if manifest[field] != freeze[field]:
            raise ValueError(f"Reference manifest differs from the freeze in {field}")
    if (manifest["status"] != "passed" or manifest["source"]["sha256"] != freeze["source_sha256"]
            or manifest["dependencies"] != freeze["reference_environment"]):
        raise ValueError("Reference manifest status, source, or environment differs from the freeze")
    for fold in (*DEVELOPMENT_FOLDS, "test"):
        approved = freeze["folds"][fold]
        actual = manifest["folds"][fold]
        if (actual["molecules"] != approved["rows"]
                or actual["membership_sha256"] != approved["membership_sha256"]):
            raise ValueError(f"Reference manifest differs from the {fold} freeze")
    folds = {}
    for fold in DEVELOPMENT_FOLDS:
        name = f"{fold}.tsv"
        approved = freeze["folds"][fold]
        if manifest["file_sha256"][name] != approved["tsv_sha256"]:
            raise ValueError(f"{name} manifest SHA-256 differs from the freeze")
        data = checked_bytes(directory / name, approved["tsv_sha256"])
        folds[fold] = read_fold(data, fold, approved)
    if {row.id for row in folds["train"]} & {row.id for row in folds["validation"]}:
        raise ValueError("Train and validation IDs overlap")
    return folds
