"""Measure development inference, freeze the benchmark, predict, then score once."""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .benchmark_eval import (bootstrap, common_ids, independent_scores, keyed, score_vectors,
                             tsv_bytes, tsv_rows)
from .benchmark_inference import guarded_predict, measure
from .benchmark_selection import (GRAPH, MEDIAN, RIDGE, ROOT, STOCHASTIC, XGB, collect, final_fits,
                                  protocol_inputs, read_json, sha)
from .data import atomic_write, digest, json_bytes
from .development import checked_bytes, load_development, read_fold
from .features import MORGAN
from .split import Molecule, components, digest_ids
from .structures import keys, parse_smiles


CODE = tuple(f"src/molprop/{name}.py" for name in (
    "__init__", "benchmark", "benchmark_eval", "benchmark_inference", "benchmark_selection",
    "data", "development", "baselines", "features", "graph_train", "graphs", "split", "structures"))
PROTOCOL_FILES = ("configs/benchmark-v1.toml", "docs/benchmark-protocol-v1.md",
                  "configs/aqsoldb-freeze.toml", "configs/baselines.toml", "configs/mpnn.toml")
FROZEN = "frozen.json"
SEAL = "prediction-seal.json"
EVENT = "scoring-event.json"
DIAGNOSTICS = "test-structure-diagnostics.tsv"


def exclusive_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(json_bytes(record))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def study(work, protocol, freeze, dev):
    selection = collect(protocol, freeze, dev["validation"], work)
    return selection, final_fits(protocol, freeze, dev["validation"], work, selection)


def fit_id(fit):
    return fit["family"] if fit["seed"] is None else f"{fit['family']}-{fit['seed']}"


def serving(fits, protocol):
    return [fit for fit in fits if fit["seed"] in (None, protocol["serving_seed"])]


def execution_pairs(fits, backend, protocol, *, timing=False):
    for fit in fits:
        graph = fit["family"] == GRAPH
        if graph != (backend == "graph"):
            continue
        device = protocol["devices"][fit["family"]]
        yield fit, device
        if graph and timing:
            yield fit, "cpu"


def timing_rows(validation, protocol):
    count = protocol["timing"]["rows"]
    rows = [(row.id, row.smiles) for row in sorted(validation, key=lambda row: row.id)[:count]]
    if len(rows) != count:
        raise ValueError("Insufficient verified validation IDs for timing")
    return rows


def time_models(work, output, protocol, freeze, dev, backend):
    _, fits = study(work, protocol, freeze, dev)
    selected = serving(fits, protocol)
    rows = timing_rows(dev["validation"], protocol)
    measurements = []
    for fit, device in execution_pairs(selected, backend, protocol, timing=True):
        measurements.extend(measure(fit, device, rows, protocol["timing"]))
    target = output / f"timing-{backend}.json"
    exclusive_json(target, {"sample_membership_sha256": digest_ids(key for key, _ in rows),
                            "settings": protocol["timing"], "measurements": measurements})
    return target


def checked_timings(output, fits, protocol, validation):
    sample_hash = digest_ids(key for key, _ in timing_rows(validation, protocol))
    measurements, hashes = [], {}
    for backend in ("classical", "graph"):
        name = f"timing-{backend}.json"
        blob = (output / name).read_bytes()
        evidence = json.loads(blob)
        hashes[name] = digest(blob)
        if evidence["settings"] != protocol["timing"] or evidence["sample_membership_sha256"] != sample_hash:
            raise ValueError("Timing sample or settings differ from protocol")
        measurements.extend(evidence["measurements"])
    expected = {
        (fit["family"], fit["seed"], fit["artifact_sha256"], device, size, boundary)
        for backend in ("classical", "graph")
        for fit, device in execution_pairs(serving(fits, protocol), backend, protocol, timing=True)
        for size in protocol["timing"]["batch_sizes"]
        for boundary in ("model_only", "smiles_to_prediction")
    }
    actual = set()
    for item in measurements:
        key = tuple(item[field] for field in ("family", "seed", "artifact_sha256", "device", "batch_size", "boundary"))
        if key in actual or item["environment"]["device"].split(":")[0] != item["device"]:
            raise ValueError("Duplicate timing or incorrect actual device")
        if item["family"] == GRAPH and item["environment"]["cpu_threads"] != protocol["timing"]["torch_cpu_threads"]:
            raise ValueError("Graph timing thread count differs from protocol")
        if item["family"] != GRAPH and item["environment"]["blas_thread_limit"] != protocol["timing"]["blas_threads"]:
            raise ValueError("Classical timing thread count differs from protocol")
        durations = item["pass_seconds"]
        if (len(durations) != protocol["timing"]["passes"] or
                any(not math.isfinite(value) or value <= 0 for value in durations) or
                item["median_molecules_per_second"] != statistics.median(protocol["timing"]["rows"] / t for t in durations)):
            raise ValueError("Invalid timing durations or throughput")
        actual.add(key)
    if actual != expected:
        raise ValueError("Timing coverage does not match the selected artifacts, devices and batches")
    return measurements, hashes, sample_hash


def freeze_benchmark(work, output, protocol, freeze, dev, manifest, preflight):
    selection, fits = study(work, protocol, freeze, dev)
    if (preflight.get("status") != "passed" or preflight["manifest_sha256"] != freeze["manifest_sha256"]
            or preflight["code_sha256"] != fingerprints(CODE)
            or preflight["test_sha256"] != fingerprints(("tests/test_benchmark.py",))):
        raise ValueError("Completed fixture preflight for the current code is required")
    measurements, timing_hashes, sample = checked_timings(output, fits, protocol, dev["validation"])
    pinned_files = ("test_inputs.tsv", "held_out/test_labels.tsv")
    record = {
        "schema_version": "1", "status": "frozen", "frozen_utc": now(), "protocol": protocol,
        "split": freeze, "selection": selection, "fits": fits,
        "serving": next(fit_id(fit) for fit in serving(fits, protocol)
                        if fit["family"] == selection["serving_default"]),
        "preflight": preflight, "code_sha256": fingerprints(CODE), "protocol_sha256": fingerprints(PROTOCOL_FILES),
        "expected_test": {"file_sha256": {name: manifest["file_sha256"][name] for name in pinned_files},
                          "components": manifest["folds"]["test"]["components"]},
        "inference": {"sample_membership_sha256": sample, "measurements": measurements,
                      "file_sha256": timing_hashes},
    }
    target = output / FROZEN
    exclusive_json(target, record)
    return target


def fingerprints(paths, root=ROOT):
    return {name: sha(root / name) for name in paths}


def fixture_preflight(output, freeze):
    names = ("tests/test_benchmark.py",)
    code, tests = fingerprints(CODE), fingerprints(names)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", *names], cwd=ROOT, check=True,
                            capture_output=True, text=True)
    if code != fingerprints(CODE) or tests != fingerprints(names):
        raise ValueError("Code changed during preflight")
    target = output / "preflight.json"
    exclusive_json(target, {"status": "passed", "manifest_sha256": freeze["manifest_sha256"],
                            "code_sha256": code, "test_sha256": tests, "pytest_output": result.stdout.strip()})
    print(result.stdout.strip())
    return target


def verify_frozen(output, expected, freeze, *, root=ROOT):
    if not expected:
        raise ValueError("A separately recorded frozen SHA-256 is required")
    record = json.loads(checked_bytes(output / FROZEN, expected))
    if record["status"] != "frozen" or record["schema_version"] != "1" or record["split"] != freeze:
        raise ValueError("Completed freeze for the approved split required")
    for field in ("code_sha256", "protocol_sha256"):
        if record[field] != fingerprints(record[field], root):
            raise ValueError(f"Frozen {field} differs from local files")
    for fit in record["fits"]:
        checked_bytes(root / fit["artifact"], fit["artifact_sha256"])
    for name, expected_timing in record["inference"]["file_sha256"].items():
        checked_bytes(output / name, expected_timing)
    return record


def read_inputs(path, record):
    blob = checked_bytes(path, record["expected_test"]["file_sha256"]["test_inputs.tsv"])
    inputs = keyed(tsv_rows(blob, ("id", "canonical_smiles")))
    fold = record["split"]["folds"]["test"]
    if len(inputs) != fold["rows"] or digest_ids(inputs) != fold["membership_sha256"]:
        raise ValueError("Test inputs differ from the approved membership")
    return inputs


def predict_backend(output, record, frozen_sha, inputs, backend):
    target = output / f"predictions-{backend}"
    target.mkdir(exist_ok=False)
    protocol = record["protocol"]
    files = {}
    for fit, device in execution_pairs(record["fits"], backend, protocol):
        predictions, failures = guarded_predict(fit, device, sorted(inputs.items()), protocol["prediction_batch_size"])
        if predictions.keys() & failures.keys() or predictions.keys() | failures.keys() != inputs.keys():
            raise ValueError("Prediction/failure ID accounting mismatch")
        name = fit_id(fit)
        files[name] = {}
        for filename, blob in (
            (f"{name}.tsv", tsv_bytes(("id", "predicted_logS"), sorted(predictions.items()))),
            (f"{name}-failures.json", json_bytes(failures)),
        ):
            atomic_write(target / filename, blob)
            files[name][f"{target.name}/{filename}"] = digest(blob)
    result = target / "receipt.json"
    exclusive_json(result, {"frozen_sha256": frozen_sha, "files": files})
    return result


def read_partitions(output, files, inputs, expected_fits):
    if files.keys() != set(expected_fits):
        raise ValueError("Prediction fit keys differ from the frozen fits")
    predictions, failure_counts = {}, {}
    for fit, paths in files.items():
        prediction_names = [name for name in paths if name.endswith(".tsv")]
        failure_names = [name for name in paths if name.endswith("-failures.json")]
        if len(paths) != 2 or len(prediction_names) != 1 or len(failure_names) != 1:
            raise ValueError("Incomplete prediction and failure artifacts")
        rows = tsv_rows(checked_bytes(output / prediction_names[0], paths[prediction_names[0]]),
                        ("id", "predicted_logS"))
        values = keyed(((key, float(value)) for key, value in rows), inputs)
        failures = json.loads(checked_bytes(output / failure_names[0], paths[failure_names[0]]))
        if values.keys() & failures.keys() or values.keys() | failures.keys() != inputs.keys():
            raise ValueError(f"Missing, extra, or duplicate prediction/failure IDs for {fit}")
        if any(not math.isfinite(value) for value in values.values()):
            raise ValueError(f"Nonfinite sealed prediction for {fit}")
        predictions[fit] = values
        failure_counts[fit] = dict(sorted((kind, sum(item["kind"] == kind for item in failures.values()))
                                         for kind in {item["kind"] for item in failures.values()}))
    return predictions, failure_counts


def diagnostics(inputs, training, expected_components):
    generator = rdFingerprintGenerator.GetMorganGenerator(**MORGAN)

    def fingerprint(molecule_id, smiles):
        mol = parse_smiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid structure for similarity at {molecule_id}")
        return generator.GetFingerprint(mol)

    train = [fingerprint(row.id, row.smiles) for row in training]
    molecules = [Molecule(key, smiles, *keys(smiles), 0.0) for key, smiles in inputs.items()]
    groups = list(components(molecules))
    if len(groups) != expected_components:
        raise ValueError(f"Expected {expected_components} test components, found {len(groups)}")
    rows = []
    for group in groups:
        component = digest_ids(molecule.id for molecule in group)
        for molecule in group:
            similarities = DataStructs.BulkTanimotoSimilarity(fingerprint(molecule.id, molecule.smiles), train)
            rows.append((molecule.id, component, max(similarities)))
    return tsv_bytes(("id", "component_id", "max_train_tanimoto"), sorted(rows))


def seal_predictions(output, record, frozen_sha, inputs, train):
    target = output / SEAL
    if target.exists():
        raise ValueError("Prediction seal already exists")
    files, receipts = {}, {}
    for backend in ("classical", "graph"):
        name = f"predictions-{backend}/receipt.json"
        blob = (output / name).read_bytes()
        receipt = json.loads(blob)
        if receipt["frozen_sha256"] != frozen_sha or files.keys() & receipt["files"].keys():
            raise ValueError("Prediction receipts have mismatched freezes or duplicate fit IDs")
        files.update(receipt["files"])
        receipts[name] = digest(blob)
    values, _ = read_partitions(output, files, inputs, [fit_id(fit) for fit in record["fits"]])
    cohort = common_ids(inputs, values.values())
    blob = diagnostics(inputs, train, record["expected_test"]["components"])
    atomic_write(output / DIAGNOSTICS, blob)
    exclusive_json(target, {"status": "sealed", "frozen_sha256": frozen_sha, "files": files,
                            "receipts": receipts, "diagnostics_sha256": digest(blob),
                            "test_rows": len(inputs), "common_rows": len(cohort),
                            "common_membership_sha256": digest_ids(cohort)})
    return target


def preflight_score(output, record, frozen_sha, seal_sha, inputs):
    if not seal_sha:
        raise ValueError("A separately recorded prediction seal SHA-256 is required")
    seal = json.loads(checked_bytes(output / SEAL, seal_sha))
    if seal["status"] != "sealed" or seal["frozen_sha256"] != frozen_sha or seal["test_rows"] != len(inputs):
        raise ValueError("Completed prediction seal for this freeze is required")
    for name, expected in seal["receipts"].items():
        checked_bytes(output / name, expected)
    predictions, failures = read_partitions(output, seal["files"], inputs, [fit_id(fit) for fit in record["fits"]])
    cohort = common_ids(inputs, predictions.values())
    if len(cohort) != seal["common_rows"] or digest_ids(cohort) != seal["common_membership_sha256"]:
        raise ValueError("Sealed common cohort differs from verified predictions")
    diag_blob = checked_bytes(output / DIAGNOSTICS, seal["diagnostics_sha256"])
    rows = tsv_rows(diag_blob, ("id", "component_id", "max_train_tanimoto"))
    diag = keyed(((key, (component, float(similarity))) for key, component, similarity in rows),
                 inputs, complete=True)
    if (len({item[0] for item in diag.values()}) != record["expected_test"]["components"]
            or any(not 0 <= item[1] <= 1 for item in diag.values())):
        raise ValueError("Invalid sealed structure diagnostics")
    return predictions, failures, cohort, diag


def band_summary(boundaries, inputs, cohort, diag, labels, predictions):
    results = []
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        def in_band(key):
            similarity = diag[key][1]
            return lower <= similarity < upper or similarity == upper == 1.0

        keys = [key for key in cohort if in_band(key)]
        scores = {}
        if keys:
            actual = [labels[key] for key in keys]
            for family, fits in predictions.items():
                per_fit = [score_vectors(actual, [values[key] for key in keys]) for values in fits]
                scores[family] = summarize(per_fit)
        results.append({"lower": lower, "upper": upper, "upper_inclusive": upper == 1.0,
                        "test_rows": sum(in_band(key) for key in inputs), "common_rows": len(keys), "models": scores})
    return results


def summarize(scores):
    result = {}
    for name in ("mae", "rmse", "r2"):
        values = [score[name] for score in scores]
        defined = all(value is not None for value in values)
        result[name] = {"mean": statistics.mean(values) if defined else None,
                        "sample_sd": statistics.stdev(values) if len(values) > 1 and defined else None}
    return result


def dashboard(record, frozen_sha, seal_sha, inputs, labels, predictions, failures, cohort, diag):
    protocol = record["protocol"]
    actual = [labels[key] for key in cohort]
    models, by_family = {}, {}
    largest_difference = 0.0
    for fit in record["fits"]:
        name, family = fit_id(fit), fit["family"]
        values = [predictions[name][key] for key in cohort]
        scores = score_vectors(actual, values)
        independent = independent_scores(actual, values)
        if any((scores[key] is None) != (independent[key] is None) for key in scores):
            raise ValueError("Independent score undefined status differs")
        differences = [abs(scores[key] - independent[key]) for key in scores if scores[key] is not None]
        largest_difference = max(largest_difference, *differences)
        models.setdefault(family, []).append({
            "seed": fit["seed"], "config_value": fit["value"], "held_out": scores,
            "validation": fit["validation"], "coverage": {"successful": len(predictions[name]),
                "failed": len(inputs) - len(predictions[name]), "failure_counts": failures[name]},
            "training": fit["training"], "training_device": protocol["devices"][family],
        })
        by_family.setdefault(family, []).append(predictions[name])
    if largest_difference > protocol["metrics_atol"]:
        raise ValueError("Independent held-out metrics differ")
    parameters = {MEDIAN: "strategy", RIDGE: "alpha", XGB: "max_depth", GRAPH: "dropout"}
    families = {family: {"fits": fits, "aggregate": summarize([fit["held_out"] for fit in fits]),
                         "configuration": {"parameter": parameters[family], "value": fits[0]["config_value"]}}
                for family, fits in models.items()}
    reference = record["selection"]["classical_reference"]
    paired = {}
    for key in cohort:
        delta = []
        for seed in protocol["final_seeds"]:
            left = predictions[f"{GRAPH}-{seed}"][key]
            right = predictions[f"{reference}-{seed}" if reference in STOCHASTIC else reference][key]
            delta.append(abs(left - labels[key]) - abs(right - labels[key]))
        paired[key] = statistics.mean(delta)
    uncertainty = bootstrap(paired, {key: diag[key][0] for key in cohort}, protocol["bootstrap"])
    inference = [{key: value for key, value in item.items() if key not in ("pass_seconds", "environment")}
                 for item in record["inference"]["measurements"]]
    hardware = {item["family"] + "/" + item["device"]: item["environment"]
                for item in record["inference"]["measurements"]}
    return {
        "schema_version": "1", "benchmark": "Project AqSolDB scaffold-aware split",
        "provenance": {"tdc_datafile": 4259610, "split": record["split"],
                       "frozen_sha256": frozen_sha, "prediction_seal_sha256": seal_sha},
        "metric_units": {"mae": "log10(mol/L)", "rmse": "log10(mol/L)", "r2": "dimensionless"},
        "coverage": {"test_rows": len(inputs), "common_rows": len(cohort), "excluded_from_common": len(inputs) - len(cohort),
                     "test_components": record["expected_test"]["components"],
                     "successful_predictions": sum(len(values) for values in predictions.values()),
                     "prediction_failures": sum(len(inputs) - len(values) for values in predictions.values())},
        "models": families, "paired_uncertainty": {"reference": reference, **uncertainty},
        "held_out_first_by_mean_mae": min(families, key=lambda family: families[family]["aggregate"]["mae"]["mean"]),
        "serving_default": record["serving"], "timing_settings": protocol["timing"],
        "inference": inference, "hardware": hardware,
        "similarity_bands": band_summary(protocol["similarity_bands"], inputs, cohort, diag, labels, by_family),
        "independent_metrics_max_abs_difference": largest_difference,
        "limitations": ["Project split and protocol differ from the TDC leaderboard.",
                        "Paired interval is conditional on this split and these trained checkpoints.",
                        "Timing applies to the recorded desktop, thread counts, and input sample.",
                        "Model comparison uses the common successful test cohort."],
    }


def score_once(output, record, frozen_sha, seal_sha, inputs, labels_path):
    event = output / EVENT
    target = output / "benchmark.json"
    if event.exists() or target.exists():
        raise ValueError("Scoring event already exists; retain the original benchmark")
    predictions, failures, cohort, diag = preflight_score(output, record, frozen_sha, seal_sha, inputs)
    entry = {"status": "started", "started_utc": now(), "frozen_sha256": frozen_sha,
             "prediction_seal_sha256": seal_sha}
    exclusive_json(event, entry)
    try:
        expected = record["expected_test"]["file_sha256"]["held_out/test_labels.tsv"]
        rows = read_fold(checked_bytes(labels_path, expected), "test", record["split"]["folds"]["test"])
        if {row.id: row.smiles for row in rows} != inputs:
            raise ValueError("Exact held-out input/label ID and structure join failed")
        labels = {row.id: row.label for row in rows}
        result = dashboard(record, frozen_sha, seal_sha, inputs, labels, predictions, failures, cohort, diag)
        exclusive_json(target, result)
    except Exception as error:
        atomic_write(event, json_bytes({**entry, "status": "failed", "finished_utc": now(), "error": str(error)}))
        raise
    atomic_write(event, json_bytes({**entry, "status": "scored", "finished_utc": now(),
                                    "labels_sha256": expected, "benchmark_sha256": sha(target)}))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("time", "preflight", "freeze", "predict", "seal", "score"))
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--backend", choices=("classical", "graph"))
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--seal-sha256")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--labels", type=Path)
    args = parser.parse_args()
    protocol, freeze = protocol_inputs()
    dev = load_development(args.data_dir, freeze)
    if args.action == "time":
        if not args.work or not args.backend:
            parser.error("time requires --work and --backend")
        result = time_models(args.work, args.output, protocol, freeze, dev, args.backend)
    elif args.action == "preflight":
        result = fixture_preflight(args.output, freeze)
    elif args.action == "freeze":
        if not args.work or not args.preflight:
            parser.error("freeze requires --work and --preflight")
        manifest = json.loads(checked_bytes(args.data_dir / "manifest.json", freeze["manifest_sha256"]))
        result = freeze_benchmark(args.work, args.output, protocol, freeze, dev, manifest, read_json(args.preflight))
    else:
        if not args.inputs:
            parser.error("held-out operation requires --inputs")
        record = verify_frozen(args.output, args.freeze_sha256, freeze)
        inputs = read_inputs(args.inputs, record)
        if args.action == "predict":
            if not args.backend:
                parser.error("predict requires --backend")
            result = predict_backend(args.output, record, args.freeze_sha256, inputs, args.backend)
        elif args.action == "seal":
            result = seal_predictions(args.output, record, args.freeze_sha256, inputs, dev["train"])
        else:
            if not args.labels:
                parser.error("score requires --labels")
            result = score_once(args.output, record, args.freeze_sha256, args.seal_sha256, inputs, args.labels)
    print(f"{result} {sha(result)}")


if __name__ == "__main__":
    main()
