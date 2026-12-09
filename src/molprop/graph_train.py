"""Train, diagnose, and verify the fixed molecular MPNN."""

import argparse
import csv
import io
import json
import math
import os
import platform
import random
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from .data import atomic_write, digest, json_bytes
from .development import checked_bytes, load_development
from .graphs import GRAPH_SCHEMA, MPNN, graph, load_checkpoint, predict, predict_batches


CHECKPOINT = "best.pt"
PREDICTIONS = "validation_predictions.tsv"
HISTORY = "history.json"
METADATA = "metadata.json"


def resolve_device(name):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA was requested but is unavailable (Torch {torch.__version__})")
    return torch.device("cuda:0" if name == "cuda" else "cpu")


def configure(seed, threads, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def device_info(device):
    packages = ("torch", "torch-geometric", "rdkit", "numpy", "Pillow")
    result = {
        "python": platform.python_version(), "platform": platform.platform(), "device": str(device),
        "processor": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
        "packages": {name: version(name) for name in packages}, "torch_cuda_build": torch.version.cuda,
        "precision": "FP32", "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cpu_threads": torch.get_num_threads(), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if device.type == "cuda":
        result["device_name"] = torch.cuda.get_device_name(device)
        result["compute_capability"] = list(torch.cuda.get_device_capability(device))
        result["device_total_mib"] = torch.cuda.get_device_properties(device).total_memory / 2**20
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=10,
            )
            result["nvidia_driver"] = driver.splitlines()[device.index]
        except (OSError, subprocess.SubprocessError, IndexError):
            result["nvidia_driver"] = None
    return result


def supervised(rows):
    datasets = []
    for row in rows:
        item = graph(row.id, row.smiles)
        item.y = torch.tensor([row.label], dtype=torch.float32)
        if not torch.isfinite(item.y).all():
            raise ValueError(f"{row.id}: approved target is not representable in FP32")
        datasets.append(item)
    if [item.molecule_id for item in datasets] != [row.id for row in rows]:
        raise ValueError("Graph IDs differ from approved development IDs")
    return datasets


def save_checkpoint(path, model, architecture, state_dict=None):
    state = ({name: value.detach().cpu() for name, value in model.state_dict().items()}
             if state_dict is None else state_dict)
    buffer = io.BytesIO()
    torch.save({"format_version": 1, "graph_schema": GRAPH_SCHEMA["version"],
                "architecture": architecture, "state_dict": state}, buffer)
    atomic_write(path, buffer.getvalue())


def smoke(device):
    configure(11, 4, device)
    model = MPNN(128, 3, 0.1).to(device)
    batch = Batch.from_data_list([graph("a", "CCO"), graph("b", "CC(=O)O")]).to(device)
    target = torch.tensor([1.0, -1.0], device=device)
    tensors = (batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.ptr, target)
    if any(value.device != device for value in (*tensors, *model.parameters())):
        raise ValueError("Smoke tensors or parameters are on the wrong device")
    if not batch.num_edges:
        raise ValueError("Smoke batch requires bonds")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    parameter = model.layers[0].message_mlp[0].weight
    before = parameter.detach().clone()
    prediction = model(batch)
    loss = nn.functional.smooth_l1_loss(prediction, target)
    loss.backward()
    gradient = parameter.grad
    optimizer.step()
    synchronize(device)
    grad_norm = gradient.norm().item()
    change = (parameter.detach() - before).abs().max().item()
    if (prediction.shape != (2,) or not prediction.isfinite().all() or not loss.isfinite()
            or not gradient.isfinite().all() or not math.isfinite(grad_norm) or grad_norm <= 0
            or not math.isfinite(change) or change <= 0):
        raise ValueError("Smoke failed finite forward/backward or optimizer parameter-change gate")
    return {"status": "passed", "environment": device_info(device), "graphs": batch.num_graphs,
            "directed_edges": batch.num_edges, "prediction": prediction.detach().cpu().tolist(),
            "loss": loss.item(), "message_gradient_l2": grad_norm, "message_parameter_max_change": change}


def ordered_join(rows, predictions):
    ids = {row.id for row in rows}
    if predictions.keys() != ids or not all(math.isfinite(value) for value in predictions.values()):
        raise ValueError("Missing, extra, or nonfinite predictions for approved IDs")
    return [row.label for row in rows], [predictions[row.id] for row in rows]


def scores(rows, predictions):
    labels, values = (np.asarray(seq, dtype=np.float64) for seq in ordered_join(rows, predictions))
    residual = values - labels
    squared = float(np.mean(residual ** 2))
    variance = float(np.var(labels))
    return {"mae": float(np.mean(np.abs(residual))), "rmse": math.sqrt(squared),
            "r2": 1 - squared / variance if variance else None}


def independent_scores(rows, predictions):
    labels, values = ordered_join(rows, predictions)
    count = len(rows)
    mean = math.fsum(labels) / count
    sst = math.fsum((value - mean) ** 2 for value in labels)
    residuals = [label - value for label, value in zip(labels, values, strict=True)]
    sse = math.fsum(value ** 2 for value in residuals)
    return {"mae": math.fsum(abs(value) for value in residuals) / count,
            "rmse": math.sqrt(sse / count), "r2": 1 - sse / sst if min(labels) != max(labels) else None}


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    weighted_loss = torch.zeros((), device=device)
    count = 0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(batch), batch.y)
        loss.backward()
        optimizer.step()
        weighted_loss += loss.detach() * batch.num_graphs
        count += batch.num_graphs
    average = weighted_loss.item() / count
    if not math.isfinite(average):
        raise ValueError("Nonfinite training loss")
    return average


def loader(graphs, settings, seed=None):
    return DataLoader(graphs, batch_size=settings["batch_size"], num_workers=settings["num_workers"],
                      shuffle=seed is not None, generator=torch.Generator().manual_seed(seed)
                      if seed is not None else None)


def training_components(config, device):
    settings = config["training"]
    model = MPNN(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    return model, optimizer, nn.SmoothL1Loss(beta=settings["beta"])


def prediction_bytes(predictions):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerow(["id", "predicted_logS"])
    writer.writerows((key, repr(predictions[key])) for key in sorted(predictions))
    return stream.getvalue().encode()


def train(config, freeze, folds, device, seed, output):
    settings = config["training"]
    configure(seed, settings["cpu_threads"], device)
    output.mkdir(parents=True, exist_ok=False)
    graphs, graph_stats = {}, {}
    for fold, rows in folds.items():
        start = perf_counter()
        graphs[fold] = supervised(rows)
        graph_stats[fold] = {"graphs": len(graphs[fold]), "seconds": perf_counter() - start,
                             "failures": 0, "bondless": sum(item.num_edges == 0 for item in graphs[fold])}
    if device.type == "cuda":
        synchronize(device)  # Initialize the CUDA device before accessing allocator counters.
        torch.cuda.reset_peak_memory_stats(device)
    model, optimizer, loss_fn = training_components(config, device)
    batches = loader(graphs["train"], settings, seed)
    validation_batches = list(loader(graphs["validation"], settings))
    history, elapsed_training = [], 0.0
    best_epoch, best_mae = 0, math.inf
    synchronize(device)
    started = perf_counter()
    for epoch in range(1, settings["max_epochs"] + 1):
        started_training = perf_counter()
        loss = train_epoch(model, batches, optimizer, loss_fn, device)
        synchronize(device)
        seconds = perf_counter() - started_training
        elapsed_training += seconds
        predictions = predict_batches(model, validation_batches, device)
        metrics = scores(folds["validation"], predictions)
        history.append({"epoch": epoch, "train_loss": loss, "training_seconds": seconds, "validation": metrics})
        if metrics["mae"] < best_mae:
            best_epoch, best_mae = epoch, metrics["mae"]
            best_predictions, best_metrics = predictions, metrics
            best_weights = {name: value.detach().to(device="cpu", copy=True)
                            for name, value in model.state_dict().items()}
        print(f"seed {seed} epoch {epoch}: validation MAE {metrics['mae']:.6f} (best epoch {best_epoch})",
              flush=True, file=sys.stderr)
        if epoch - best_epoch >= settings["patience"]:
            break
    synchronize(device)
    elapsed_fit = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    save_checkpoint(output / CHECKPOINT, model, config["model"], best_weights)
    atomic_write(output / HISTORY, json_bytes(history))
    atomic_write(output / PREDICTIONS, prediction_bytes(best_predictions))
    filenames = (CHECKPOINT, HISTORY, PREDICTIONS)
    metadata = {
        "seed": seed, "resolved_config": config, "graph_schema": GRAPH_SCHEMA, "frozen_split": freeze,
        "environment": device_info(device), "graphs": graph_stats, "best_epoch": best_epoch,
        "epochs": len(history), "validation_metrics": best_metrics, "validation_predictions": len(best_predictions),
        "prediction_failures": 0, "training_seconds": elapsed_training, "fit_selection_seconds": elapsed_fit,
        "peak_cuda_allocated_mib": peak,
        "file_sha256": {name: digest((output / name).read_bytes()) for name in filenames},
    }
    atomic_write(output / METADATA, json_bytes(metadata))
    return {"seed": seed, "best_epoch": best_epoch, "validation_metrics": best_metrics}


def diagnose(config, freeze, rows, device, seed, output):
    settings = config["training"]
    configure(seed, settings["cpu_threads"], device)
    count = config["diagnostic"]["rows"]
    subset = sorted(rows, key=lambda row: row.id)[:count]
    if len(subset) != count or config["model"]["dropout"] != 0:
        raise ValueError("Diagnostic requires the configured subset size and zero dropout")
    graphs = supervised(subset)
    output.mkdir(parents=True, exist_ok=False)
    model, optimizer, loss_fn = training_components(config, device)
    batches = loader(graphs, settings, seed)
    initial = scores(subset, predict(model, graphs, device, settings["batch_size"]))["mae"]
    history = []
    for epoch in range(1, settings["max_epochs"] + 1):
        loss = train_epoch(model, batches, optimizer, loss_fn, device)
        final = scores(subset, predict(model, graphs, device, settings["batch_size"]))["mae"]
        history.append({"epoch": epoch, "train_loss": loss, "training_mae": final})
        if final <= config["diagnostic"]["target_mae"]:
            break
    synchronize(device)
    evidence = {
        "passed": final <= config["diagnostic"]["target_mae"], "seed": seed,
        "initial_training_mae": initial, "final_training_mae": final, "epochs": epoch,
        "subset_ids": [row.id for row in subset], "resolved_config": config,
        "frozen_split": freeze, "environment": device_info(device), "history": history,
    }
    atomic_write(output / "diagnostic.json", json_bytes(evidence))
    return {key: evidence[key] for key in ("passed", "seed", "initial_training_mae", "final_training_mae", "epochs")}


def read_predictions(blob):
    reader = csv.reader(io.StringIO(blob.decode(), newline=""), delimiter="\t", strict=True)
    if next(reader, None) != ["id", "predicted_logS"]:
        raise ValueError("Invalid prediction TSV header")
    result = {}
    for molecule_id, number in reader:
        if molecule_id in result:
            raise ValueError(f"{molecule_id}: duplicate predicted ID")
        result[molecule_id] = float(number)
    return result


def parity(rows, expected, actual, atol, rtol):
    _, left = ordered_join(rows, expected)
    _, right = ordered_join(rows, actual)
    difference = np.abs(np.asarray(left) - right)
    return {"passed": bool(np.all(difference <= atol + rtol * np.abs(left))),
            "rows": len(rows), "atol": atol, "rtol": rtol,
            "max_abs_difference": float(difference.max()), "worst_id": rows[int(difference.argmax())].id}


def verify(config, freeze, validation, device, run):
    metadata_bytes = (run / METADATA).read_bytes()
    metadata = json.loads(metadata_bytes)
    if (metadata["frozen_split"] != freeze or metadata["resolved_config"] != config
            or metadata["graph_schema"] != GRAPH_SCHEMA or metadata["environment"]["device"] != str(device)):
        raise ValueError("Run freeze, recipe, or same-device verification target differs")
    configure(metadata["seed"], config["training"]["cpu_threads"], device)
    hashes = metadata["file_sha256"]
    expected = read_predictions(checked_bytes(run / PREDICTIONS, hashes[PREDICTIONS]))
    checked_bytes(run / HISTORY, hashes[HISTORY])
    independent = independent_scores(validation, expected)
    settings = config["verification"]
    differences = {}
    for name, value in independent.items():
        reference = metadata["validation_metrics"][name]
        differences[name] = (abs(value - reference) if value is not None and reference is not None else
                             None if value is reference else "undefined mismatch")
    metrics_passed = all(value is None or (isinstance(value, float) and value <= settings["metrics_atol"])
                         for value in differences.values())
    blob = checked_bytes(run / CHECKPOINT, hashes[CHECKPOINT])
    graphs = supervised(validation)
    size = config["training"]["batch_size"]
    same = predict(load_checkpoint(blob, device), graphs, device, size)
    synchronize(device)
    cpu = predict(load_checkpoint(blob), graphs, "cpu", size)
    compare_same = parity(validation, expected, same, settings["same_device_atol"], settings["same_device_rtol"])
    compare_cpu = parity(validation, expected, cpu, settings["cpu_atol"], settings["cpu_rtol"])
    result = {
        "passed": metrics_passed and compare_same["passed"] and compare_cpu["passed"],
        "validation_rows": len(validation), "independent_metrics": independent,
        "metric_abs_differences": differences, "metric_atol": settings["metrics_atol"],
        "same_device_reload": compare_same, "cpu_reload": compare_cpu,
        "metadata_sha256": digest(metadata_bytes), "environment": device_info(device),
    }
    atomic_write(run / "verification.json", json_bytes(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    smoke_parser = subcommands.add_parser("smoke")
    smoke_parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    smoke_parser.add_argument("--output", type=Path)
    for name in ("train", "diagnose", "verify"):
        command = subcommands.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--data-dir", required=True, type=Path)
        command.add_argument("--device", required=True, choices=("cpu", "cuda"))
        command.add_argument("--run-dir" if name == "verify" else "--output-dir",
                             dest="output", required=True, type=Path)
        if name != "verify":
            command.add_argument("--seed", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        device = resolve_device(args.device)
        if args.action == "smoke":
            result = smoke(device)
            if args.output:
                atomic_write(args.output, json_bytes(result))
        else:
            config = tomllib.loads(args.config.read_text(encoding="utf-8"))
            freeze = tomllib.loads((args.config.parent / config["freeze"]).read_text(encoding="utf-8"))
            folds = load_development(args.data_dir, freeze)
            if args.action == "verify":
                result = verify(config, freeze, folds["validation"], device, args.output)
            else:
                if args.seed not in config["seeds"]:
                    raise ValueError("Seed is not approved in the configuration")
                if args.action == "diagnose":
                    result = diagnose(config, freeze, folds["train"], device, args.seed, args.output)
                else:
                    result = train(config, freeze, folds, device, args.seed, args.output)
        print(json_bytes(result).decode(), end="")
        return 0 if result.get("passed", True) else 2
    except (OSError, RuntimeError, TypeError, KeyError, ValueError, csv.Error) as error:
        print(f"MPNN {args.action}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
