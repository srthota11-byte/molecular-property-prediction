"""Verify sampled development predictions through a local CPU app HTTP endpoint."""

import argparse
import csv
import io
import json
import math
import tomllib
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from molprop.benchmark_eval import keyed, tsv_rows
from molprop.data import atomic_write, json_bytes
from molprop.development import checked_bytes, load_development
from molprop.serving_bundle import APPROVED, MODELS, PUBLIC_FILE, project_benchmark
from molprop.split import digest_ids


def fetch(url, request=None):
    with urlopen(request if request is not None else url, timeout=30) as response:
        return json.load(response)


def verify(root, url):
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path or parsed.query or parsed.fragment:
        raise ValueError("Use a local app base URL such as http://127.0.0.1:8000")
    url = url.rstrip("/")
    sources = root / "runs/phase3-benchmark"
    frozen = json.loads(checked_bytes(sources / "frozen.json", APPROVED["frozen.json"]))
    original = json.loads(checked_bytes(sources / "benchmark.json", APPROVED["benchmark.json"]))
    event = json.loads(checked_bytes(sources / "scoring-event.json", APPROVED["scoring-event.json"]))
    assert event["benchmark_sha256"] == APPROVED["benchmark.json"]
    public = project_benchmark(original)
    assert fetch(url + "/api/benchmark") == fetch(url + "/" + PUBLIC_FILE) == public
    for model_id, model in public["models"].items():
        reference = original["models"][model_id]
        assert model["aggregate"] == reference["aggregate"]
        assert model["configuration"] == reference["configuration"]
        for projected, measured in zip(model["fits"], reference["fits"], strict=True):
            assert projected["seed"] == measured["seed"] and projected["held_out"] == measured["held_out"]
            assert projected["training"] == measured["training"]
    assert public["coverage"] == original["coverage"]
    assert public["paired_uncertainty"] == original["paired_uncertainty"]
    assert public["similarity_bands"] == original["similarity_bands"]
    for projected, measured in zip(public["inference"], original["inference"], strict=True):
        assert all(measured[key] == value for key, value in projected.items())
    assert fetch(url + "/api/health") == {"status": "ok", "device": "cpu"}
    assert fetch(url + "/api/ready") == {"status": "ready", "models": len(MODELS)}
    assert fetch(url + "/api/models")["default"] == "mpnn"
    pin = tomllib.loads((root / "configs/aqsoldb-freeze.toml").read_text(encoding="utf-8"))
    validation = sorted(load_development(root / "data/dev-phase1", pin)["validation"], key=lambda row: row.id)[:32]
    names = list(MODELS)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("id", "smiles"))
    writer.writerows((f"check-{i}", row.smiles) for i, row in enumerate(validation, 1))
    body = stream.getvalue().encode("utf-8")
    endpoint = url + "/api/batch?" + urlencode([("model", model) for model in names])
    batch = fetch(endpoint, Request(endpoint, body, {"Content-Type": "text/csv"}))
    assert batch["models"] == names and len(batch["rows"]) == len(validation)
    results = {}
    for model, settings in MODELS.items():
        fit = next(fit for fit in frozen["fits"] if fit["family"] == model and fit["seed"] == settings["seed"])
        path = (root / fit["artifact"]).with_name("validation_predictions.tsv")
        blob = checked_bytes(path, fit["validation_predictions_sha256"])
        if model == "train_median":
            header = ("id", "train_median", "ridge_descriptors", "xgb_morgan_descriptors")
        else:
            header = ("id", "predicted_logS")
        expected = keyed((fields[0], float(fields[1])) for fields in tsv_rows(blob, header))
        tol = (1e-4, 1e-5) if model == "mpnn" else (1e-9, 1e-9)
        differences = []
        for index, (row, saved) in enumerate(zip(batch["rows"], validation, strict=True), 1):
            assert row["id"] == f"check-{index}" and row["row"] == index and row["error"] is None
            assert row["canonical_smiles"] == saved.smiles
            actual, target = row["predictions"][model], expected[saved.id]
            difference = abs(actual - target)
            assert math.isfinite(actual) and difference <= tol[0] + tol[1] * abs(target), (model, difference)
            differences.append(difference)
        results[model] = {"rows": len(differences), "max_abs_difference": max(differences),
                          "atol": tol[0], "rtol": tol[1]}
    return {"url": url, "status": "passed", "subset": "first 32 validation IDs in lexical order",
            "membership_sha256": digest_ids(row.id for row in validation), "public_benchmark_equal": True,
            "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json_bytes(verify(Path.cwd(), args.url))
    atomic_write(args.output, result)
    print(result.decode(), end="")


if __name__ == "__main__":
    main()
