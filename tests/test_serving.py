import base64
import json

import pytest

from molprop.data import digest, json_bytes
from molprop.serving_bundle import APPROVED, DEFAULT, MANIFEST, MODELS, PUBLIC_FILE, project_benchmark, verify_bundle

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from molprop.app import create_app
from molprop.serving import MAX_CSV_BYTES, MAX_ROWS, Service


class Predictor:
    benchmark = {"schema_version": "1"}

    def predict(self, model, structures):
        return {key: -float(len(smiles)) for key, smiles in reversed(structures)}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path, predictor_factory=lambda _: Predictor())) as client:
        yield client


def test_bundle_rejects_changed_bytes(tmp_path, monkeypatch):
    files = {key: {"path": f"{key}.fixture", "sha256": digest(key.encode())} for key in MODELS}
    for key, values in files.items():
        (tmp_path / values["path"]).write_bytes(key.encode())
    data = json_bytes({"schema_version": "1"})
    (tmp_path / PUBLIC_FILE).write_bytes(data)
    manifest = {"schema_version": "1", "sources": APPROVED, "default": DEFAULT, "models": files,
                "benchmark": {"path": PUBLIC_FILE, "sha256": digest(data)}}
    payload = json_bytes(manifest)
    path = tmp_path / MANIFEST
    path.write_bytes(payload)
    pin = digest(payload)
    assert verify_bundle(tmp_path, pin)[0]["mpnn"] == b"mpnn"
    target = tmp_path / files["mpnn"]["path"]
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_bundle(tmp_path, pin)
    monkeypatch.setattr("molprop.serving_bundle.MANIFEST_PIN", pin)
    with pytest.raises(ValueError, match="SHA-256"):
        with TestClient(create_app(tmp_path)):
            pytest.fail("App became ready with an altered checkpoint")
    target.write_bytes(b"mpnn")
    (tmp_path / PUBLIC_FILE).write_bytes(b"changed")
    with pytest.raises(ValueError, match=PUBLIC_FILE):
        verify_bundle(tmp_path, pin)
    (tmp_path / PUBLIC_FILE).write_bytes(data)
    path.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match=MANIFEST):
        verify_bundle(tmp_path, pin)


def test_projection_nested_allowlist_and_values():
    metrics = {"mae": 0.7640021193179157, "rmse": 1.0542, "r2": 0.7964}
    aggregate = {key: {"mean": value, "sample_sd": 0.004, "private": "omit"} for key, value in metrics.items()}
    fit = {"seed": 11, "training_device": "cpu", "held_out": {**metrics, "molecule_id": "private"},
           "coverage": {"successful": 1748, "failed": 0, "failure_ids": ["private"]},
           "training": {"fit_wall_seconds": 1.5, "path": "C:/private"}}
    hardware = {"logical_cpus": 12, "device_name": "RTX 3060",
                "xgboost_build": {"libxgboost": "C:/private"}}
    timing = {"rows": 128, "passes": 10, "warmup": 3, "batch_sizes": [1, 128],
              "blas_threads": 1, "torch_cpu_threads": 4}
    settings = {"replicates": 10_000, "seed": 2027, "rng": "PCG64", "quantiles": [.025, .975],
                "unit": "component", "estimand": "paired error difference"}
    source = {
        "schema_version": "1", "benchmark": "Fixture", "held_out_first_by_mean_mae": "xgb_morgan_descriptors",
        "serving_default": "mpnn-11", "metric_units": {key: "unit" for key in metrics}, "limitations": ["Fixture only"],
        "provenance": {"tdc_datafile": 4259610, "frozen_sha256": "hash", "prediction_seal_sha256": "hash",
                       "split": {"folds": {key: {"rows": rows, "private": "omit"}
                                           for key, rows in [("train", 6120), ("validation", 874), ("test", 1748)]},
                                 "source_sha256": "hash", "manifest_sha256": "hash",
                                 "preprocessing_version": "1", "split_version": "1", "seed": 42}},
        "models": {key: {"aggregate": aggregate, "fits": [fit],
                         "configuration": {"parameter": "alpha", "value": 10, "secret": "private"}}
                   for key in MODELS},
        "coverage": dict.fromkeys(("test_rows", "common_rows", "excluded_from_common", "prediction_failures",
                                   "successful_predictions", "test_components"), 0),
        "paired_uncertainty": {"reference": "xgb_morgan_descriptors", "point": .0037, "lower": -.0297, "upper": .0381,
                               "molecules": 1748, "components": 849, "settings": settings},
        "similarity_bands": [{"lower": 0, "upper": .4, "upper_inclusive": False, "test_rows": 559, "common_rows": 559,
                              "models": {"mpnn": aggregate}, "private": "omit"}],
        "inference": [{"family": "mpnn", "seed": 11, "device": "cuda", "batch_size": 128, "boundary": "model_only",
                       "median_molecules_per_second": 16255.1, "environment": hardware}],
        "timing_settings": timing, "hardware": {f"{key}/cpu": hardware for key in MODELS} | {"mpnn/cuda": hardware},
    }
    public = project_benchmark(source)
    assert public["models"]["mpnn"]["fits"][0]["held_out"] == metrics
    assert public["models"]["mpnn"]["aggregate"]["mae"]["mean"] == metrics["mae"]
    assert public["paired_uncertainty"]["point"] == .0037
    assert public["inference"][0]["median_molecules_per_second"] == 16255.1
    serialized = json.dumps(public)
    assert not any(key in serialized for key in ("private", "libxgboost", "molecule_id", "failure_ids", "environment"))


def test_single_defaults_depiction_and_charged_stereo(client):
    assert client.get("/api/health").json()["device"] == "cpu"
    assert client.get("/api/ready").json()["models"] == 4
    assert client.get("/api/models").json()["default"] == DEFAULT
    assert client.get("/api/benchmark").json() == {"schema_version": "1"}
    result = client.post("/api/predict", json={"smiles": "[NH3+][C@@H](C)C(=O)O"}).json()
    assert set(result["predictions"]) == {DEFAULT}
    assert "@" in result["canonical_smiles"] and "+" in result["canonical_smiles"]
    assert base64.b64decode(result["png_base64"]).startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize(("smiles", "code"), [
    ("not-a-smiles", "invalid_smiles"), ("CC.O", "disconnected_structure"),
    ("O", "outside_supported_scope"), ("C" * 2049, "oversize_input"),
    ("C" * 257, "oversize_input"), ("CC O", "invalid_smiles"), ("CC\x00O", "invalid_smiles"),
])
def test_single_input_dispositions(client, smiles, code):
    response = client.post("/api/predict", json={"smiles": smiles})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == code


def test_unknown_and_repeated_model_ids(client):
    for names, code in [(["missing"], "unknown_model"), (["mpnn", "mpnn"], "invalid_models")]:
        response = client.post("/api/predict", json={"smiles": "CCO", "models": names})
        assert response.status_code == 422 and response.json()["error"]["code"] == code


CSV = {"Content-Type": "text/csv"}


def test_mixed_batch_retains_duplicate_rows_and_alignment(client):
    response = client.post("/api/batch?model=mpnn&model=train_median", headers=CSV,
                           content="\ufeffid,smiles\nrepeat,CCO\nbad,CC.C\nrepeat,CCO\nend,CCCC\n".encode())
    rows = response.json()["rows"]
    assert response.status_code == 200
    assert [row["row"] for row in rows] == [1, 2, 3, 4]
    assert [row["id"] for row in rows] == ["repeat", "bad", "repeat", "end"]
    assert rows[0]["predictions"] == rows[2]["predictions"] == {"mpnn": -3, "train_median": -3}
    assert rows[1]["error"]["code"] == "disconnected_structure"
    assert rows[3]["predictions"]["mpnn"] == -4


def test_batch_bounds_apply_to_declared_and_received_bytes(client):
    response = client.post("/api/batch", headers={**CSV, "Content-Length": str(MAX_CSV_BYTES + 1)}, content=b"smiles\nCC")
    assert response.status_code == 413
    body = iter([b"smiles\n", b"X" * (MAX_CSV_BYTES - 7), b"\n"])
    assert client.post("/api/batch", headers=CSV, content=body).status_code == 413
    body = iter([b"smiles\n", b"X" * MAX_CSV_BYTES])
    assert client.post("/api/batch", headers={**CSV, "Content-Length": "7"}, content=body).status_code == 413
    response = client.post("/api/batch", headers=CSV, content=b"smiles\n" + b"CC\n" * (MAX_ROWS + 1))
    assert response.json()["error"]["code"] == "too_many_rows"
    assert client.post("/api/batch", headers=CSV, content=b"smiles\n" + b"CC\n" * MAX_ROWS).status_code == 200


@pytest.mark.parametrize("body", [b"ID,smiles\nx", b'smiles\n"C', b"bad\nCC", b"smiles\n", b"smiles\n\xff"])
def test_malformed_csv(client, body):
    response = client.post("/api/batch", headers=CSV, content=body)
    assert response.status_code == 400 and response.json()["error"]["code"] == "invalid_csv"


def test_wrong_prediction_ids_get_a_row_error():
    class Bad(Predictor):
        def predict(self, model, structures):
            return {"wrong": -1.0}

    rows = Service(Bad()).batch(b"smiles\nCC\nCC", ["mpnn"])["rows"]
    assert all(row["error"]["code"] == "prediction_failure" and not row["predictions"] for row in rows)
