"""Stage and verify the approved local serving bundle without training or scoring."""

import argparse
import json
from pathlib import Path

from .data import atomic_write, digest, json_bytes
from .development import checked_bytes


APPROVED = {
    "frozen.json": "fce52a2683cb1fde15d5ef03d0ba25665e3904701b13aa7937f14ddec6576685",
    "benchmark.json": "fe3206d82752312c73d54cc5548b18d446acccb6c5a030105e546daebfcb3545",
    "scoring-event.json": "9b9839d0cb8eb67e1b1f6c5c2cf08d69b8c2ee196c91925e57306174d3d3c5ee",
}
MODELS = {
    "mpnn": {"label": "MPNN", "family": "Message-passing network", "parameter": "dropout", "value": 0.0, "seed": 11},
    "xgb_morgan_descriptors": {"label": "XGBoost", "family": "Morgan fingerprints + descriptors",
                               "parameter": "max_depth", "value": 6, "seed": 11},
    "ridge_descriptors": {"label": "Ridge", "family": "Molecular descriptors", "parameter": "alpha", "value": 10.0, "seed": None},
    "train_median": {"label": "Train median", "family": "Constant reference", "parameter": "strategy", "value": "fixed", "seed": None},
}
DEFAULT = "mpnn"
PUBLIC_FILE = "benchmark-public.json"
MANIFEST = "serving-manifest.json"
MANIFEST_PIN = "ebd53f12c26561a6ccbf5eba1f319c047bfc51d9b85ebae0337b4c6f03cd6ab2"
METRICS = ("mae", "rmse", "r2")


def select(record, *fields):
    return {field: record[field] for field in fields}


def public_aggregate(record):
    return {metric: select(record[metric], "mean", "sample_sd") for metric in METRICS}


def project_benchmark(source):
    """Project only named aggregate fields from a verified Phase 3 score."""
    provenance = source["provenance"]
    split = provenance["split"]
    models = {}
    for model_id in MODELS:
        entry = source["models"][model_id]
        models[model_id] = {
            "configuration": select(entry["configuration"], "parameter", "value"),
            "aggregate": public_aggregate(entry["aggregate"]),
            "fits": [{
                **select(fit, "seed", "training_device"),
                "held_out": select(fit["held_out"], *METRICS),
                "coverage": select(fit["coverage"], "successful", "failed"),
                "training": {field: fit["training"][field] for field in (
                    "fit_wall_seconds", "fit_selection_seconds", "train_representation_seconds",
                    "validation_representation_seconds", "peak_cuda_allocated_mib", "best_epoch", "epochs",
                ) if field in fit["training"]},
            } for fit in entry["fits"]],
        }
    uncertainty = source["paired_uncertainty"]
    hardware = {}
    for model_id in MODELS:
        for device in ("cpu", "cuda") if model_id == DEFAULT else ("cpu",):
            name = f"{model_id}/{device}"
            record = source["hardware"][name]
            hardware[name] = {
                "device": device,
                "label": record["device_name"] if device == "cuda" else "AMD Ryzen 5 7600X",
                "logical_cpus": record["logical_cpus"],
                "threads": record.get("cpu_threads", record.get("xgb_threads") or record.get("blas_thread_limit")),
            }
    return {
        "schema_version": "1", "benchmark": source["benchmark"], "source_schema_version": source["schema_version"],
        "provenance": {
            **select(provenance, "tdc_datafile", "frozen_sha256", "prediction_seal_sha256"),
            **select(split, "source_sha256", "manifest_sha256", "split_version", "preprocessing_version", "seed"),
            "benchmark_sha256": APPROVED["benchmark.json"], "scoring_event_sha256": APPROVED["scoring-event.json"],
        },
        "split_sizes": {fold: split["folds"][fold]["rows"] for fold in ("train", "validation", "test")},
        "metric_units": select(source["metric_units"], *METRICS), "models": models,
        "coverage": select(source["coverage"], "test_rows", "common_rows", "excluded_from_common",
                           "prediction_failures", "successful_predictions", "test_components"),
        "paired_uncertainty": {
            **select(uncertainty, "reference", "point", "lower", "upper", "molecules", "components"),
            "settings": select(uncertainty["settings"], "replicates", "seed", "rng", "quantiles", "unit", "estimand"),
        },
        "similarity_bands": [{
            **select(band, "lower", "upper", "upper_inclusive", "test_rows", "common_rows"),
            "models": {model_id: public_aggregate(band["models"][model_id])
                       for model_id in MODELS if model_id in band["models"]},
        } for band in source["similarity_bands"]],
        "inference": [select(item, "family", "seed", "device", "batch_size", "boundary", "median_molecules_per_second")
                      for item in source["inference"]],
        "timing_settings": select(source["timing_settings"], "batch_sizes", "rows", "warmup", "passes",
                                  "blas_threads", "torch_cpu_threads"),
        "hardware": hardware, "limitations": list(source["limitations"]),
        **select(source, "held_out_first_by_mean_mae", "serving_default"),
    }


def safe_path(directory, relative):
    path = Path(relative)
    target = (directory / path).resolve()
    if path.is_absolute() or not target.is_relative_to(directory.resolve()):
        raise ValueError("Artifact path must stay inside its bundle or source workspace")
    return target


def stage(root, output):
    source = root / "runs/phase3-benchmark"
    frozen, benchmark, event = (json.loads(checked_bytes(source / name, expected))
                                for name, expected in APPROVED.items())
    seal_hash = event["prediction_seal_sha256"]
    if (event["status"] != "scored" or event["frozen_sha256"] != APPROVED["frozen.json"]
            or event["benchmark_sha256"] != APPROVED["benchmark.json"]
            or benchmark["provenance"]["frozen_sha256"] != event["frozen_sha256"]
            or benchmark["provenance"]["prediction_seal_sha256"] != seal_hash
            or frozen["status"] != "frozen" or frozen["serving"] != "mpnn-11"
            or benchmark["serving_default"] != frozen["serving"]
            or benchmark["provenance"]["split"] != frozen["split"]
            or event["labels_sha256"] != frozen["expected_test"]["file_sha256"]["held_out/test_labels.tsv"]):
        raise ValueError("Approved benchmark, scoring event and freeze do not agree")
    checked_bytes(source / "prediction-seal.json", seal_hash)
    artifacts = {}
    manifest = {"schema_version": "1", "sources": APPROVED, "default": DEFAULT, "models": {}}
    for model_id, settings in MODELS.items():
        fits = [fit for fit in frozen["fits"] if fit["family"] == model_id and fit["seed"] == settings["seed"]]
        if len(fits) != 1 or fits[0]["value"] != settings["value"]:
            raise ValueError(f"Frozen serving choice differs for {model_id}")
        fit = fits[0]
        suffix = ".pt" if model_id == DEFAULT else ".joblib"
        relative = f"models/{model_id}{suffix}"
        artifacts[relative] = checked_bytes(safe_path(root, fit["artifact"]), fit["artifact_sha256"])
        manifest["models"][model_id] = {"path": relative, "sha256": fit["artifact_sha256"]}
    projection = json_bytes(project_benchmark(benchmark))
    manifest["benchmark"] = {"path": PUBLIC_FILE, "sha256": digest(projection)}
    payload = json_bytes(manifest)
    if digest(payload) != MANIFEST_PIN:
        raise ValueError("Generated serving manifest differs from the approved projection and checkpoint pins")
    output.mkdir(parents=True, exist_ok=False)
    for relative, blob in artifacts.items():
        atomic_write(output / relative, blob)
    atomic_write(output / PUBLIC_FILE, projection)
    atomic_write(output / MANIFEST, payload)
    return {"manifest_sha256": digest(payload), "public_benchmark_sha256": digest(projection)}


def verify_bundle(directory, expected_manifest=None):
    manifest = json.loads(checked_bytes(directory / MANIFEST, expected_manifest or MANIFEST_PIN))
    if (manifest["schema_version"] != "1" or manifest["sources"] != APPROVED
            or manifest["default"] != DEFAULT or manifest["models"].keys() != MODELS.keys()
            or manifest["benchmark"]["path"] != PUBLIC_FILE):
        raise ValueError("Serving manifest contract mismatch")
    blobs = {}
    for model_id, record in manifest["models"].items():
        blobs[model_id] = checked_bytes(safe_path(directory, record["path"]), record["sha256"])
    benchmark = json.loads(checked_bytes(safe_path(directory, PUBLIC_FILE), manifest["benchmark"]["sha256"]))
    return blobs, benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage",))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage(args.root, args.output), indent=2))


if __name__ == "__main__":
    main()
