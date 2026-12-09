"""Fetch, prepare, and audit the pinned TDC AqSolDB distribution."""

import argparse
import csv
import io
import json
import math
import os
import platform
import sys
import tempfile
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from urllib.request import Request, urlopen

from rdkit import Chem, rdBase

from .split import SEED, TARGETS, Molecule, assign, check_overlap, digest_ids
from .structures import canonical, keys, parse_smiles


HEADER = ("Drug_ID", "Drug", "Y")
PREPROCESSING_VERSION = "1"
SPLIT_VERSION = "1"
ORIGINAL_URL = "https://dataverse.harvard.edu/api/access/datafile/3407241"
TOLERANCE = 1e-12


@dataclass(frozen=True)
class Pin:
    url: str
    file_id: int
    sha256: str
    size: int
    rows: int
    timeout_seconds: int


def digest(data):
    return sha256(data).hexdigest()


def json_bytes(record):
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            + "\n").encode("utf-8")


def json_lines(records):
    return "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for record in records
    ).encode("utf-8")


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        temp_path.write_bytes(data)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def verify(pin, data):
    if len(data) != pin.size:
        raise ValueError(f"Source size differs from expected {pin.size} bytes "
                         f"(read {len(data)}). Restore the exact pinned file.")
    observed = digest(data)
    if observed != pin.sha256:
        raise ValueError(f"Source SHA-256 differs from expected {pin.sha256} (found {observed}). "
                         "Restore the exact pinned file.")


def verified_cache(pin, cache):
    if not cache.is_file():
        raise ValueError(f"Cache missing at {cache}. Run fetch first.")
    with cache.open("rb") as handle:
        data = handle.read(pin.size + 1)
    verify(pin, data)
    return data


def tabular_text(field):
    # Dataverse wraps strings in double quotes and permits literal inner quotes.
    return field[1:-1] if len(field) >= 2 and field[0] == field[-1] == '"' else field


def parse_tsv(data, expected_rows):
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""),
                            delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, [])
        if tuple(header) != HEADER:
            raise ValueError(f"Expected TSV header {HEADER}; found {header!r}")
        rows = []
        for index, row in enumerate(reader, 1):
            if len(row) != len(HEADER):
                raise ValueError(f"Source row {index}: expected {len(HEADER)} fields, found {len(row)}")
            source_id, smiles, target = row
            rows.append((tabular_text(source_id), tabular_text(smiles), target))
    except UnicodeDecodeError as error:
        raise ValueError("Source is not valid UTF-8") from error
    if len(rows) != expected_rows:
        raise ValueError(f"Source row count: expected {expected_rows}, got {len(rows)}")
    return rows


def source_record(pin):
    return {"url": pin.url, "file_id": pin.file_id, "sha256": pin.sha256,
            "size": pin.size, "rows": pin.rows, "delimiter": "\t", "header": list(HEADER)}


def fetch(pin, cache, local_file=None, refresh=False):
    metadata = cache.with_suffix(cache.suffix + ".retrieval.json")
    record = source_record(pin)
    if local_file is None and cache.exists() and not refresh:
        parse_tsv(verified_cache(pin, cache), pin.rows)
        if metadata.is_file():
            try:
                previous = json.loads(metadata.read_bytes())
                if isinstance(previous, dict) and all(previous.get(k) == v for k, v in record.items()):
                    return previous
            except (ValueError, UnicodeError):
                pass
        record.update(acquisition="existing_cache", retrieved_utc=None)
    else:
        if local_file is not None:
            stream = local_file.open("rb")
        else:
            request = Request(pin.url, headers={"User-Agent": f"molprop/{version('molprop')}"})
            stream = urlopen(request, timeout=pin.timeout_seconds)
        with stream:
            data = stream.read(pin.size + 1)
        verify(pin, data)
        parse_tsv(data, pin.rows)
        atomic_write(cache, data)
        record.update(acquisition="local_file" if local_file is not None else "download",
                      retrieved_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    atomic_write(metadata, json_bytes(record))
    return record


def finite_label(text):
    try:
        value = float(text)
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def preprocess(source_rows):
    audit = []
    candidates = defaultdict(list)
    for index, (source_id, raw_smiles, raw_label) in enumerate(source_rows, 1):
        smiles = raw_smiles.strip()
        mol = parse_smiles(smiles)
        label = finite_label(raw_label)
        row = {"source_row": index, "Drug_ID": source_id, "raw_smiles": raw_smiles, "raw_Y": raw_label}
        audit.append(row)
        if not smiles:
            row["disposition"] = "blank_smiles"
        elif mol is None:
            row["disposition"] = "invalid_smiles"
        elif label is None:
            row["disposition"] = "invalid_label"
        elif len(Chem.GetMolFrags(mol)) != 1:
            row["disposition"] = "disconnected"
        elif not any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()):
            row["disposition"] = "no_carbon"
        else:
            candidates[canonical(mol)].append((row, label))

    molecules, retained = [], {}
    for smiles, members in sorted(candidates.items()):
        try:
            identity, scaffold = keys(smiles)
        except (ValueError, RuntimeError) as error:
            for row, _ in members:
                row.update(disposition="grouping_key_failure", grouping_error=str(error))
            continue
        molecule_id = "mol-" + digest(smiles.encode("utf-8"))
        values = sorted(value for _, value in members)
        mid = len(values) // 2
        label = values[mid]
        if len(values) % 2 == 0:
            lower = values[mid - 1]
            # Use an overflow-safe mean for finite, same-sign extremes.
            total = lower + label
            label = total / 2 if math.isfinite(total) else lower / 2 + label / 2
        if label == 0:
            label = 0.0
        for index, (row, _) in enumerate(members):
            row.update(disposition="merged" if index else "retained", molecule_id=molecule_id)
        molecules.append(Molecule(molecule_id, smiles, identity, scaffold, label))
        retained[molecule_id] = {
            "source_rows": [row["source_row"] for row, _ in members],
            "multiplicity": len(members),
            "distinct_labels": len(set(values)),
            "conflicting_member_count": len(values) - max(Counter(values).values()),
        }
    dispositions = Counter(row["disposition"] for row in audit)
    merged = dispositions.pop("merged", 0)
    kept = dispositions.pop("retained", 0)
    assert kept == len(molecules) and len(audit) == kept + merged + sum(dispositions.values())
    accounting = {
        "raw": len(audit), "rejected": sum(dispositions.values()), "merged": merged, "retained": kept,
        "exclusions": dict(dispositions),
        "duplicate_groups": sum(info["multiplicity"] > 1 for info in retained.values()),
        "conflicting_duplicate_groups": sum(info["distinct_labels"] > 1 for info in retained.values()),
    }
    return molecules, audit, retained, accounting


def split_tsv(molecules, *, labels=True):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(["id", "canonical_smiles", "logS"] if labels else ["id", "canonical_smiles"])
    for molecule in molecules:
        row = [molecule.id, molecule.smiles]
        if labels:
            row.append(repr(molecule.logS))
        writer.writerow(row)
    return stream.getvalue().encode("utf-8")


def build(pin, data):
    verify(pin, data)
    molecules, audit, retained, accounting = preprocess(parse_tsv(data, pin.rows))
    folds = assign(molecules)
    total = len(molecules)
    overlap = check_overlap(folds)
    blockers = []
    expected = Counter({m.id: 1 for m in molecules})
    assigned = Counter(m.id for members in folds.values() for m, _ in members)
    complete = len(expected) == total and assigned == expected
    if not complete:
        blockers.append("Fold assignment does not cover every retained molecule exactly once")
    for pair, fields in overlap.items():
        for field, count in fields.items():
            if count:
                blockers.append(f"{pair} shares {count} {field} keys")

    outputs, stats = {}, {}
    sizes = Counter()
    groups = []
    for fold, members in folds.items():
        count = len(members)
        sizes.update(component for _, component in members)
        fold_molecules = [m for m, _ in members]
        acyclic = sum(m.scaffold.startswith("acyclic:") for m in fold_molecules)
        percentage = 100 * count / total if total else 0.0
        stats[fold] = {
            "molecules": count, "components": len({component for _, component in members}),
            "acyclic": acyclic, "percent": percentage, "target_percent": TARGETS[fold],
            "membership_sha256": digest_ids(m.id for m in fold_molecules),
        }
        if not count:
            blockers.append(f"{fold} is empty")
        if total and abs(100 * count - TARGETS[fold] * total) > 5 * total:
            blockers.append(f"{fold} is {percentage:.4f}% against target {TARGETS[fold]}% "
                            "(more than five percentage points)")
        if fold == "test":
            outputs["test_inputs.tsv"] = split_tsv(fold_molecules, labels=False)
            outputs["held_out/test_labels.tsv"] = split_tsv(fold_molecules)
        else:
            outputs[f"{fold}.tsv"] = split_tsv(fold_molecules)
        for molecule, component in members:
            groups.append(dict(asdict(molecule), **retained[molecule.id], fold=fold, component=component))
    outputs["private/source_rows.jsonl"] = json_lines(audit)
    outputs["private/retained_groups.jsonl"] = json_lines(sorted(groups, key=lambda group: group["id"]))
    manifest = {
        "source": source_record(pin),
        "preprocessing_version": PREPROCESSING_VERSION, "split_version": SPLIT_VERSION,
        "dependencies": {"python": platform.python_version(), "rdkit": rdBase.rdkitVersion,
                         "numpy": version("numpy"), "Pillow": version("Pillow")},
        "seed": SEED, "fold_tie_order": list(TARGETS), "accounting": accounting, "folds": stats,
        "acyclic": sum(fold["acyclic"] for fold in stats.values()),
        "components": len(sizes),
        "largest_components": [
            {"id": component, "molecules": size}
            for component, size in sorted(sizes.items(), key=lambda item: (-item[1], item[0]))[:10]
        ],
        "overlap": overlap, "all_retained_assigned_once": complete,
        "blockers": blockers, "status": "blocked" if blockers else "passed",
        "file_sha256": {name: digest(blob) for name, blob in outputs.items()},
    }
    outputs["manifest.json"] = json_bytes(manifest)
    return outputs, manifest


def provenance(pin, tdc_data, original, output):
    verify(pin, tdc_data)
    tdc_rows = parse_tsv(tdc_data, pin.rows)
    original_bytes = original.read_bytes()
    stream = io.StringIO(original_bytes.decode("utf-8-sig"), newline="")
    delimiter = "\t" if "\t" in stream.readline() else ","
    stream.seek(0)
    # The Dataverse TSV can contain literal quotes in text columns and wraps
    # SMILES in quotes. For CSV input, use ordinary CSV quoting instead.
    quoting = csv.QUOTE_NONE if delimiter == "\t" else csv.QUOTE_MINIMAL
    reader = csv.DictReader(stream, delimiter=delimiter, quoting=quoting, strict=True)
    if not {"SMILES", "Solubility"} <= set(reader.fieldnames or ()):
        raise ValueError("Original deposit lacks SMILES and Solubility columns")
    original_rows = list(reader)
    if len(tdc_rows) != len(original_rows):
        raise ValueError(f"Cannot compare row order: TDC has {len(tdc_rows)} rows, "
                         f"original has {len(original_rows)}")
    counts = Counter()
    failures = {"tdc_only": 0, "original_only": 0, "both": 0}
    discrepant = []
    for index, ((source_id, raw_tdc, raw_target), original_row) in enumerate(
        zip(tdc_rows, original_rows, strict=True), 1
    ):
        raw_original = original_row["SMILES"]
        original_target = original_row["Solubility"]
        if None in original_row or raw_original is None or original_target is None:
            raise ValueError(f"Invalid original deposit fields at source row {index}")
        if delimiter == "\t":
            raw_original = tabular_text(raw_original)
        tdc_label, orig_label = finite_label(raw_target), finite_label(original_target)
        aligned = (tdc_label is not None and orig_label is not None
                   and abs(tdc_label - orig_label) <= TOLERANCE)
        counts["target_aligned"] += aligned
        counts["identical_smiles_text"] += raw_tdc == raw_original
        tdc_mol, orig_mol = parse_smiles(raw_tdc.strip()), parse_smiles(raw_original.strip())
        tdc_key = canonical(tdc_mol) if tdc_mol is not None else None
        original_key = canonical(orig_mol) if orig_mol is not None else None
        if tdc_key is None or original_key is None:
            failure = ("both" if tdc_key is original_key else
                       "tdc_only" if tdc_key is None else "original_only")
            failures[failure] += 1
            structure = "parse_failure"
        elif tdc_key == original_key:
            counts["canonical_agreements"] += 1
            structure = "canonical_agreement"
        else:
            counts["canonical_mismatches"] += 1
            structure = "canonical_mismatch"
        if structure != "canonical_agreement" or not aligned:
            discrepant.append({
                "source_row": index, "Drug_ID": source_id, "structure_status": structure,
                "target_aligned": aligned, "tdc_smiles": raw_tdc, "original_smiles": raw_original,
                "tdc_canonical": tdc_key, "original_canonical": original_key,
            })

    report = {
        "original": {"url": ORIGINAL_URL, "file_id": 3407241, "version": "1.0",
                     "sha256": digest(original_bytes), "size": len(original_bytes),
                     "delimiter": delimiter, "header": reader.fieldnames},
        "tdc": source_record(pin), "rdkit": rdBase.rdkitVersion,
        "rows": len(tdc_rows), "target_abs_tolerance": TOLERANCE,
        "target_aligned": counts["target_aligned"],
        "target_mismatches": len(tdc_rows) - counts["target_aligned"],
        "identical_smiles_text": counts["identical_smiles_text"],
        "canonical_agreements": counts["canonical_agreements"],
        "canonical_mismatches": counts["canonical_mismatches"],
        "parse_failures": failures, "discrepant_rows": len(discrepant),
        "review_required": bool(discrepant),
    }
    atomic_write(output / "discrepancies.jsonl", json_lines(discrepant))
    atomic_write(output / "comparison.json", json_bytes(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("fetch", "prepare", "audit"):
        command = commands.add_parser(action)
        command.add_argument("--config", required=True, type=Path)
        if action == "fetch":
            command.add_argument("--local-file", type=Path)
            command.add_argument("--refresh", action="store_true")
        else:
            command.add_argument("--output-dir", type=Path)
            if action == "audit":
                command.add_argument("--original-file", type=Path,
                                     help="Compare the original deposit with the verified TDC file")
    args = parser.parse_args(argv)
    try:
        config = tomllib.loads(args.config.read_text(encoding="utf-8"))
        pin = Pin(**config["source"])
        cache = args.config.parent / config["paths"]["cache"]
        if args.action == "fetch":
            print(json_bytes(fetch(pin, cache, args.local_file, args.refresh)).decode(), end="")
            return 0
        output = args.output_dir or args.config.parent / config["paths"]["output"]
        data = verified_cache(pin, cache)
        if args.action == "audit" and args.original_file is not None:
            report = provenance(pin, data, args.original_file, output / "provenance")
            print(json_bytes(report).decode(), end="")
            return 0
        outputs, manifest = build(pin, data)
        if args.action == "prepare":
            for name, blob in outputs.items():
                atomic_write(output / name, blob)
        else:
            differences = []
            for name, blob in outputs.items():
                path = output / name
                if not path.is_file() or path.read_bytes() != blob:
                    differences.append(name)
            if differences:
                atomic_write(output / "audit_failure.json", json_bytes({
                    "status": "blocked", "blockers": ["Missing or changed prepared files"],
                    "files": differences,
                }))
                raise ValueError("Missing or changed prepared files: " + ", ".join(differences))
            (output / "audit_failure.json").unlink(missing_ok=True)
        print(f"{manifest['status']}: {output.resolve() / 'manifest.json'} "
              f"(SHA-256 {digest(outputs['manifest.json'])})")
        for blocker in manifest["blockers"]:
            print(f"Blocker: {blocker}", file=sys.stderr)
        return 2 if manifest["blockers"] else 0
    except (OSError, TypeError, KeyError, ValueError, csv.Error) as error:
        print(f"AqSolDB {args.action}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
