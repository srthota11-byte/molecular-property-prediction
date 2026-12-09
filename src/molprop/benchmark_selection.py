"""Preregistered benchmark fits and validation-only selection."""

import argparse
import copy
import io
import json
import math
import statistics
import tomllib
from pathlib import Path
from time import perf_counter

from .benchmark_eval import choose, keyed, score_vectors, tsv_bytes, tsv_rows
from .data import atomic_write, digest, json_bytes
from .development import checked_bytes, load_development


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "configs/benchmark-v1.toml"
GRAPH = "mpnn"
XGB = "xgb_morgan_descriptors"
RIDGE = "ridge_descriptors"
MEDIAN = "train_median"
STOCHASTIC = {XGB, GRAPH}


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return digest(path.read_bytes())


def read_config(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))


def protocol_inputs():
    protocol = read_config(PROTOCOL)
    freeze = read_config(PROTOCOL.parent / protocol["freeze"])
    return protocol, freeze


def candidate_config(protocol, family, option, seed):
    name = protocol["graph"] if family == GRAPH else protocol["baselines"]
    config = copy.deepcopy(read_config(PROTOCOL.parent / name))
    value = protocol["grid"][family][option]
    if family == GRAPH:
        config["model"]["dropout"] = value
    if family == RIDGE:
        config["models"][family]["alpha"] = value
    if family == XGB:
        config["models"][family]["max_depth"] = value
        config["seed"] = seed
    return config


def checkpoint_name(family):
    return "best.pt" if family == GRAPH else f"{family}.joblib"


def run_location(protocol, work, family, option, seed):
    prior_key = None
    if option == 0:
        if family in (MEDIAN, RIDGE) or (family == XGB and seed == 11):
            prior_key = "phase1"
        elif family == GRAPH:
            prior_key = f"graph{seed}"
    if prior_key is not None:
        pin = protocol["prior"][prior_key]
        return ROOT / pin["path"], pin
    return work / f"{family}-option{option}-seed{seed}", None


def fit_classical(family, config, freeze, folds, output):
    import joblib
    from threadpoolctl import threadpool_limits
    from .baselines import environment, estimator, inputs, prediction_vector, timed_features
    from .features import FEATURE_RECIPE, require_finite_training

    output.mkdir(parents=True, exist_ok=False)
    train, train_time = timed_features(folds["train"])
    validation, validation_time = timed_features(folds["validation"])
    require_finite_training(train.descriptors)
    labels = [row.label for row in folds["train"]]
    with threadpool_limits(limits=1, user_api="blas"):
        model = estimator(family, config)
        train_x = inputs(family, train)
        start = perf_counter()
        model.fit(train_x, labels)
        elapsed = perf_counter() - start
        values = prediction_vector(family, model.predict(inputs(family, validation)), len(validation.ids))
    checkpoint = io.BytesIO()
    joblib.dump(model, checkpoint, compress=3)
    name = checkpoint_name(family)
    predictions = tsv_bytes(("id", "predicted_logS"), zip(validation.ids, values.tolist(), strict=True))
    files = {name: checkpoint.getvalue(), "validation_predictions.tsv": predictions}
    for filename, blob in files.items():
        atomic_write(output / filename, blob)
    scores = score_vectors([row.label for row in folds["validation"]], values)
    atomic_write(output / "metadata.json", json_bytes({
        "frozen_split": freeze, "resolved_config": config, "environment": environment(), "family": family,
        "feature_recipe": FEATURE_RECIPE, "validation_metrics": scores, "validation_predictions": len(values),
        "fit_wall_seconds": elapsed, "train_representation_seconds": train_time,
        "validation_representation_seconds": validation_time,
        "file_sha256": {filename: digest(blob) for filename, blob in files.items()},
    }))
    return scores


def inspect_fit(protocol, freeze, validation, work, family, option, seed):
    path, pin = run_location(protocol, work, family, option, seed)
    metadata_path = path / "metadata.json"
    metadata_blob = checked_bytes(metadata_path, pin["metadata_sha256"]) if pin else metadata_path.read_bytes()
    metadata = json.loads(metadata_blob)
    config = candidate_config(protocol, family, option, seed)
    if metadata["resolved_config"] != config or metadata["frozen_split"] != freeze:
        raise ValueError(f"Config or split mismatch for {path}")
    if family == GRAPH and metadata["seed"] != seed:
        raise ValueError(f"Seed mismatch for {path}")
    if pin:
        verification = json.loads(checked_bytes(path / "verification.json", pin["verification_sha256"]))
        if not verification.get("passed", verification.get("status") == "passed") or verification["metadata_sha256"] != digest(metadata_blob):
            raise ValueError(f"Prior verification failed for {path}")
    if not pin and family != GRAPH and metadata["family"] != family:
        raise ValueError(f"Family mismatch for {path}")
    hashes = metadata["file_sha256"]
    for filename, expected in hashes.items():
        checked_bytes(path / filename, expected)
    expected_ids = {row.id for row in validation}
    data = (path / "validation_predictions.tsv").read_bytes()
    if pin and family != GRAPH:
        header = ("id", MEDIAN, RIDGE, XGB)
        index = header.index(family)
        rows = ((fields[0], float(fields[index])) for fields in tsv_rows(data, header))
        evidence = read_json(path / "metrics.json")["models"][family]
        timings = {
            "fit_wall_seconds": evidence["fit_seconds"],
            "train_representation_seconds": metadata["development_folds"]["train"]["seconds"],
            "validation_representation_seconds": metadata["development_folds"]["validation"]["seconds"],
        }
    else:
        rows = ((key, float(value)) for key, value in tsv_rows(data, ("id", "predicted_logS")))
        evidence = metadata["validation_metrics"]
        if family == GRAPH:
            timings = {
                "fit_wall_seconds": metadata["training_seconds"],
                "fit_selection_seconds": metadata["fit_selection_seconds"],
                "train_representation_seconds": metadata["graphs"]["train"]["seconds"],
                "validation_representation_seconds": metadata["graphs"]["validation"]["seconds"],
                "peak_cuda_allocated_mib": metadata["peak_cuda_allocated_mib"],
                "best_epoch": metadata["best_epoch"], "epochs": metadata["epochs"],
            }
        else:
            timings = {name: metadata[name] for name in ("fit_wall_seconds", "train_representation_seconds",
                                                         "validation_representation_seconds")}
    predictions = keyed(rows, expected_ids, complete=True)
    scores = score_vectors([row.label for row in validation], [predictions[row.id] for row in validation])
    if not all(math.isclose(scores[name], evidence[name], abs_tol=1e-12, rel_tol=0) for name in scores):
        raise ValueError(f"Independent validation metrics differ for {path}")
    return {
        "family": family, "option": option, "value": protocol["grid"][family][option], "seed": seed,
        "validation": scores, "validation_rows": len(validation), "reused": bool(pin), "config": config,
        "artifact": (path / checkpoint_name(family)).resolve().relative_to(ROOT).as_posix(),
        "artifact_sha256": hashes[checkpoint_name(family)], "metadata_sha256": digest(metadata_blob),
        "validation_predictions_sha256": hashes["validation_predictions.tsv"],
        "training": {"peak_cuda_allocated_mib": None, **timings},
        "environment": metadata["environment"],
    }


def collect(protocol, freeze, validation, work):
    families = {}
    for family in protocol["family_order"]:
        seeds = protocol["selection_seeds"] if family in STOCHASTIC else [None]
        candidates = []
        for option, value in enumerate(protocol["grid"][family]):
            fits = [inspect_fit(protocol, freeze, validation, work, family, option, seed) for seed in seeds]
            scores = [fit["validation"]["mae"] for fit in fits]
            candidates.append({"option": option, "value": value, "fits": fits, "scores": scores,
                               "mean_validation_mae": statistics.mean(scores)})
        families[family] = {"candidates": candidates, "winner": choose(candidates)["option"]}
    ranking = sorted(protocol["family_order"], key=lambda family: families[family]["candidates"][
        families[family]["winner"]]["mean_validation_mae"])
    return {"families": families, "serving_default": ranking[0],
            "classical_reference": next(family for family in ranking if family != GRAPH)}


def final_fits(protocol, freeze, validation, work, selection):
    fits = []
    for family in protocol["family_order"]:
        results = selection["families"][family]
        candidate = results["candidates"][results["winner"]]
        fits.extend(candidate["fits"])
        for seed in protocol["final_seeds"][len(protocol["selection_seeds"]):] if family in STOCHASTIC else ():
            fits.append(inspect_fit(protocol, freeze, validation, work, family, candidate["option"], seed))
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "select"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--family", choices=(MEDIAN, RIDGE, XGB, GRAPH))
    parser.add_argument("--option", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    protocol, freeze = protocol_inputs()
    folds = load_development(args.data_dir, freeze)
    if args.action == "select":
        result = collect(protocol, freeze, folds["validation"], args.work)
        atomic_write(args.work / "selection.json", json_bytes(result))
        print({name: options["winner"] for name, options in result["families"].items()})
        return
    family, option, seed = args.family, args.option, args.seed
    if family is None or option not in range(len(protocol["grid"][family])):
        parser.error("Fit requires a preregistered family and option index")
    if seed not in (protocol["final_seeds"] if family in STOCHASTIC else [None]):
        parser.error("Fit seed differs from protocol")
    if seed == 47:
        selection = collect(protocol, freeze, folds["validation"], args.work)
        if selection["families"][family]["winner"] != option:
            parser.error("Seed 47 is limited to the validation-selected candidate")
    path, pin = run_location(protocol, args.work, family, option, seed)
    if pin:
        print(inspect_fit(protocol, freeze, folds["validation"], args.work, family, option, seed)["validation"])
        return
    config = candidate_config(protocol, family, option, seed)
    if family == GRAPH:
        from .graph_train import resolve_device, train
        result = train(config, freeze, folds, resolve_device("cuda"), seed, path)
    else:
        result = fit_classical(family, config, freeze, folds, path)
    print(result)


if __name__ == "__main__":
    main()
