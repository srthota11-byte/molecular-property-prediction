"""Fit and verify the fixed CPU baselines on the approved development folds."""

import argparse
import csv
import io
import json
import math
import os
import platform
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import xgboost
from rdkit import rdBase
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import atomic_write, digest, json_bytes
from .development import DEVELOPMENT_FOLDS, checked_bytes, load_development
from .features import FEATURE_RECIPE, N_DESCRIPTORS, featurize, require_finite_training


MODEL_IDS = ("train_median", "ridge_descriptors", "xgb_morgan_descriptors")
METRICS = "metrics.json"
PREDICTIONS = "validation_predictions.tsv"
METADATA = "metadata.json"


def estimator(model, config):
    params = config["models"][model]
    if model == "train_median":
        return DummyRegressor(**params)
    imputer = SimpleImputer(strategy="median")
    if model == "ridge_descriptors":
        return Pipeline([
            ("imputer", imputer), ("scaler", StandardScaler()), ("model", Ridge(**params)),
        ])
    return Pipeline([
        ("descriptors", ColumnTransformer(
            [("imputer", imputer, slice(0, N_DESCRIPTORS))], remainder="passthrough")),
        ("model", xgboost.XGBRegressor(random_state=config["seed"], **params)),
    ])


def inputs(model, features):
    if model == "train_median":
        return np.zeros((len(features.ids), 1))
    if model == "ridge_descriptors":
        return features.descriptors
    return features.combined


def prediction_vector(model, predicted, rows):
    vector = np.asarray(predicted, dtype=np.float64)
    if vector.shape != (rows,):
        raise ValueError(f"{model} prediction shape {vector.shape} differs from ({rows},)")
    if not np.isfinite(vector).all():
        raise ValueError(f"{model} produced nonfinite validation predictions")
    return vector


def metrics(labels, predicted):
    r2 = r2_score(labels, predicted, force_finite=False) if len(labels) >= 2 and min(labels) != max(labels) else None
    return {"mae": float(mean_absolute_error(labels, predicted)),
            "rmse": float(root_mean_squared_error(labels, predicted)),
            "r2": float(r2) if r2 is not None else None}


def environment():
    packages = ["molprop", "rdkit", "numpy", "Pillow", "scikit-learn", "scipy", "joblib", "threadpoolctl"]
    packages.append("xgboost" if sys.platform == "darwin" else "xgboost-cpu")
    return {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "platform": platform.platform(), "architecture": platform.machine(),
        "processor": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
        "rdkit_runtime": rdBase.rdkitVersion, "xgboost_runtime": xgboost.__version__,
        "xgboost_build": xgboost.build_info(), "blas_thread_limit": 1,
        "packages": {package: version(package) for package in packages},
    }


def timed_features(rows):
    start = perf_counter()
    features = featurize((row.id, row.smiles) for row in rows)
    return features, perf_counter() - start


def model_file(model):
    return f"{model}.joblib"


def train(config, freeze, folds, output):
    if set(config["models"]) != set(MODEL_IDS):
        raise ValueError("Baseline config must contain the three fixed model IDs")
    output.mkdir(parents=True, exist_ok=False)
    computed = {fold: timed_features(folds[fold]) for fold in DEVELOPMENT_FOLDS}
    training, validation = (computed[fold][0] for fold in DEVELOPMENT_FOLDS)
    require_finite_training(training.descriptors)
    labels, validation_labels = ([row.label for row in folds[fold]] for fold in DEVELOPMENT_FOLDS)
    predictions, scores, hashes = {}, {}, {}
    with threadpool_limits(limits=1, user_api="blas"):
        for model in MODEL_IDS:
            fitted = estimator(model, config)
            train_x = inputs(model, training)
            start = perf_counter()
            fitted.fit(train_x, labels)
            elapsed = perf_counter() - start
            predicted = prediction_vector(model, fitted.predict(inputs(model, validation)), len(validation.ids))
            predictions[model] = dict(zip(validation.ids, predicted, strict=True))
            scores[model] = {
                **metrics(validation_labels, predicted), "fit_seconds": elapsed,
                "validation_predictions": len(predicted), "nonfinite_predictions": 0,
            }
            buffer = io.BytesIO()
            joblib.dump(fitted, buffer, compress=3)
            blob = buffer.getvalue()
            name = model_file(model)
            atomic_write(output / name, blob)
            hashes[name] = digest(blob)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(("id", *MODEL_IDS))
    for molecule_id in sorted(validation.ids):
        writer.writerow([molecule_id, *(repr(float(predictions[model][molecule_id])) for model in MODEL_IDS)])
    evaluation = {"fold": "validation", "rows": len(validation.ids), "models": scores,
                  "target": "log10(aqueous solubility / (mol/L))"}
    for name, blob in [(PREDICTIONS, stream.getvalue().encode("utf-8")), (METRICS, json_bytes(evaluation))]:
        atomic_write(output / name, blob)
        hashes[name] = digest(blob)
    metadata = {
        "resolved_config": config, "frozen_split": freeze, "environment": environment(),
        "feature_recipe": FEATURE_RECIPE, "file_sha256": hashes,
        "development_folds": {
            fold: {"rows": len(matrix.ids), "descriptor_shape": list(matrix.descriptors.shape),
                   "combined_shape": list(matrix.combined.shape), "seconds": elapsed,
                   "nonfinite_descriptors": matrix.nonfinite_counts(), "feature_failures": 0}
            for fold, (matrix, elapsed) in computed.items()
        },
        "preprocessing": {"train_median": "none", "ridge_descriptors": "median imputation then standard scaling",
                          "xgb_morgan_descriptors": "descriptor median imputation, fingerprint bits unchanged"},
    }
    atomic_write(output / METADATA, json_bytes(metadata))
    return evaluation


def read_predictions(data, ids):
    reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), delimiter="\t", strict=True)
    if next(reader, None) != ["id", *MODEL_IDS]:
        raise ValueError("Invalid prediction TSV header")
    predictions = {}
    for row in reader:
        if len(row) != len(MODEL_IDS) + 1:
            raise ValueError("Invalid prediction TSV field count")
        molecule_id, *values = row
        if molecule_id in predictions:
            raise ValueError(f"Found duplicate prediction ID {molecule_id}")
        numeric = tuple(float(value) for value in values)
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError(f"Nonfinite prediction for {molecule_id}")
        predictions[molecule_id] = numeric
    if predictions.keys() != set(ids):
        raise ValueError("Prediction IDs differ from approved validation membership")
    return np.array([predictions[molecule_id] for molecule_id in ids], dtype=np.float64)


def recompute(labels, predictions):
    # Independently compute the metrics without scikit-learn's metric functions.
    n = len(labels)
    mean = math.fsum(labels) / n
    denominator = math.fsum((y - mean) ** 2 for y in labels)
    residuals = [y - p for y, p in zip(labels, predictions, strict=True)]
    sse = math.fsum(error ** 2 for error in residuals)
    return {"mae": math.fsum(abs(error) for error in residuals) / n,
            "rmse": math.sqrt(sse / n), "r2": 1 - sse / denominator if n > 1 and min(labels) != max(labels) else None}


def verify(config, freeze, folds, run):
    """Verify a trusted, project-produced run. Joblib deserialization executes code."""
    metadata_bytes = (run / METADATA).read_bytes()
    metadata = json.loads(metadata_bytes)
    references = {"resolved_config": config, "frozen_split": freeze,
                  "feature_recipe": FEATURE_RECIPE, "environment": environment()}
    for field, expected in references.items():
        if metadata[field] != expected:
            raise ValueError(f"Run metadata differs from the current {field}")
    hashes = metadata["file_sha256"]
    validation, _ = timed_features(folds["validation"])
    labels = [row.label for row in folds["validation"]]
    saved = read_predictions(checked_bytes(run / PREDICTIONS, hashes[PREDICTIONS]), validation.ids)
    score = json.loads(checked_bytes(run / METRICS, hashes[METRICS]))
    count = len(validation.ids)
    if score["fold"] != "validation" or score["rows"] != count:
        raise ValueError("Metrics file has an invalid evaluation fold or row count")
    settings = config["verification"]
    result = {"status": "passed", "fold": "validation", "validation_rows": count,
              "metadata_sha256": digest(metadata_bytes), "tolerance": settings, "models": {}}
    with threadpool_limits(limits=1, user_api="blas"):
        for index, model in enumerate(MODEL_IDS):
            expected = saved[:, index]
            recomputed = recompute(labels, expected.tolist())
            reported = score["models"][model]
            if reported["validation_predictions"] != count or reported["nonfinite_predictions"] != 0:
                raise ValueError(f"{model} metrics have inconsistent prediction coverage")
            differences = {}
            for metric, value in recomputed.items():
                supplied = reported[metric]
                if value is None or supplied is None:
                    if value is not supplied:
                        raise ValueError(f"{model} {metric} undefined status differs")
                    differences[metric] = None
                else:
                    differences[metric] = abs(value - supplied)
                    if not math.isclose(value, supplied, abs_tol=settings["metrics_atol"], rel_tol=0.0):
                        raise ValueError(f"{model} recomputed {metric} differs from the report")
            name = model_file(model)
            fitted = joblib.load(io.BytesIO(checked_bytes(run / name, hashes[name])))
            reloaded = prediction_vector(model, fitted.predict(inputs(model, validation)), count)
            if not np.allclose(reloaded, expected, atol=settings["reload_atol"], rtol=settings["reload_rtol"]):
                offending = int(np.argmax(np.abs(reloaded - expected)))
                raise ValueError(f"{model} reload predictions differ, largest difference at {validation.ids[offending]}")
            result["models"][model] = {
                "validation_predictions": count, "recomputed_metrics": recomputed,
                "absolute_metric_differences": differences,
                "max_abs_reload_difference": float(np.max(np.abs(reloaded - expected))),
            }
    atomic_write(run / "verification.json", json_bytes(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, path_option in [("train", "--output-dir"), ("verify", "--trusted-run-dir")]:
        command = commands.add_parser(action)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--data-dir", required=True, type=Path)
        command.add_argument(path_option, dest="run_dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        config = tomllib.loads(args.config.read_text(encoding="utf-8"))
        freeze_path = args.config.parent / config["freeze"]
        freeze = tomllib.loads(freeze_path.read_text(encoding="utf-8"))
        folds = load_development(args.data_dir, freeze)
        action = train if args.action == "train" else verify
        result = action(config, freeze, folds, args.run_dir)
        print(json_bytes(result).decode(), end="")
        return 0
    except (OSError, KeyError, TypeError, ValueError, csv.Error, xgboost.core.XGBoostError) as error:
        print(f"Baseline {args.action}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
