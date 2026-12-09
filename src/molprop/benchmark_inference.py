"""Checkpoint prediction and synchronized development-only timing."""

import io
import math
import statistics
from time import perf_counter

import numpy as np

from .benchmark_selection import GRAPH, MEDIAN, ROOT, XGB
from .development import checked_bytes
from .structures import parse_smiles


class Classical:
    def __init__(self, fit):
        import joblib
        from .baselines import environment

        self.family = fit["family"]
        self.environment = {**environment(), "device": "cpu", "precision": "float64 feature matrix",
                            "xgb_threads": 4 if self.family == XGB else None}
        if self.environment["packages"] != fit["environment"]["packages"]:
            raise ValueError("Classical inference package versions differ from the fitted checkpoint")
        self.model = joblib.load(io.BytesIO(checked_bytes(ROOT / fit["artifact"], fit["artifact_sha256"])))

    def prepare(self, rows):
        from .baselines import inputs
        from .features import featurize

        if self.family == MEDIAN:
            for molecule_id, smiles in rows:
                if parse_smiles(smiles) is None:
                    raise ValueError(f"{molecule_id}: invalid SMILES")
            return np.zeros((len(rows), 1))
        return inputs(self.family, featurize(rows, include_morgan=self.family == XGB))

    def execute(self, prepared):
        return self.model.predict(prepared).tolist()

    def context(self):
        from threadpoolctl import threadpool_limits
        return threadpool_limits(limits=1, user_api="blas")

    def sync(self):
        pass


class Graph:
    def __init__(self, fit, device):
        from .graph_train import configure, device_info, resolve_device
        from .graphs import load_checkpoint

        self.device = resolve_device(device)
        configure(fit["seed"], fit["config"]["training"]["cpu_threads"], self.device)
        self.environment = device_info(self.device)
        if self.environment["packages"] != fit["environment"]["packages"]:
            raise ValueError("Graph inference package versions differ from the fitted checkpoint")
        if device == "cuda" and any(self.environment[field] != fit["environment"][field] for field in
                                    ("device_name", "compute_capability", "torch_cuda_build", "nvidia_driver")):
            raise ValueError("CUDA inference hardware or driver differs from the fitted checkpoint")
        self.model = load_checkpoint(checked_bytes(ROOT / fit["artifact"], fit["artifact_sha256"]), self.device)

    def prepare(self, rows):
        from torch_geometric.data import Batch
        from .graphs import graph

        return Batch.from_data_list([graph(key, smiles) for key, smiles in rows]).to(self.device)

    def execute(self, prepared):
        return self.model(prepared).cpu().tolist()

    def context(self):
        import torch
        return torch.inference_mode()

    def sync(self):
        from .graph_train import synchronize
        synchronize(self.device)


def runner(fit, device):
    if fit["family"] == GRAPH:
        return Graph(fit, device)
    if device != "cpu":
        raise ValueError("Classical benchmarks require CPU")
    return Classical(fit)


def batch_rows(rows, batch_size):
    return [rows[start:start + batch_size] for start in range(0, len(rows), batch_size)]


def checked_execute(predictor, prepared, count):
    values = predictor.execute(prepared)
    if len(values) != count:
        raise ValueError("Prediction shape does not match the input batch")
    return values


def measure(fit, device, rows, settings):
    predictor = runner(fit, device)
    measurements = []
    with predictor.context():
        for size in settings["batch_sizes"]:
            batches = batch_rows(rows, size)
            prepared = [predictor.prepare(batch) for batch in batches]
            for boundary in ("model_only", "smiles_to_prediction"):
                elapsed = []
                for index in range(settings["warmup"] + settings["passes"]):
                    predictor.sync()
                    start = perf_counter()
                    inputs = prepared if boundary == "model_only" else (predictor.prepare(batch) for batch in batches)
                    outputs = [checked_execute(predictor, item, len(batch))
                               for item, batch in zip(inputs, batches, strict=True)]
                    predictor.sync()
                    seconds = perf_counter() - start
                    if not all(math.isfinite(value) for batch in outputs for value in batch):
                        raise ValueError("Nonfinite prediction during timing")
                    if index >= settings["warmup"]:
                        elapsed.append(seconds)
                measurements.append({
                    "family": fit["family"], "artifact_sha256": fit["artifact_sha256"], "seed": fit["seed"],
                    "device": device, "batch_size": size, "boundary": boundary,
                    "median_molecules_per_second": statistics.median(len(rows) / value for value in elapsed),
                    "pass_seconds": elapsed, "environment": predictor.environment,
                })
    return measurements


def guarded_predict(fit, device, rows, batch_size):
    predictor = runner(fit, device)
    predictions, failures = {}, {}

    def finish(batch):
        values = checked_execute(predictor, predictor.prepare(batch), len(batch))
        for (key, _), value in zip(batch, values, strict=True):
            if math.isfinite(value):
                predictions[key] = value
            else:
                failures[key] = {"kind": "nonfinite", "reason": repr(value)}

    with predictor.context():
        for batch in batch_rows(rows, batch_size):
            try:
                finish(batch)
            except (ValueError, RuntimeError, OverflowError) as batch_error:
                for row in batch:
                    try:
                        finish([row])
                    except (ValueError, RuntimeError, OverflowError) as error:
                        failures[row[0]] = {"kind": "unsupported_or_error",
                                            "reason": str(error), "batch_reason": str(batch_error)}
        predictor.sync()
    return predictions, failures
