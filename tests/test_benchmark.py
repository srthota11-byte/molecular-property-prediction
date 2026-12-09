import json

import pytest

from molprop.benchmark import DIAGNOSTICS, EVENT, FROZEN, SEAL, score_once, verify_frozen
from molprop.benchmark_eval import bootstrap, choose, common_ids, keyed, score_vectors, tsv_bytes
from molprop.data import digest, json_bytes
from molprop.split import digest_ids


def test_lowest_mean_and_exact_tie_keep_order():
    entries = [{"scores": [1.0, 3.0]}, {"scores": [2.0, 2.0]}, {"scores": [0.5, 4.0]}]
    assert choose(entries) is entries[0]
    assert choose(entries[1:]) is entries[1]


def test_id_join_and_missing_coverage():
    first = keyed([("b", 2.0), ("a", 1.0)], {"a", "b", "c"})
    second = keyed([("c", 3.0), ("a", 4.0)], {"a", "b", "c"})
    assert common_ids({"a", "b", "c"}, [first, second]) == ["a"]
    with pytest.raises(ValueError, match="duplicate"):
        keyed([("a", 1.0), ("a", 2.0)], {"a"})
    with pytest.raises(ValueError, match="unknown"):
        keyed([("b", 1.0)], {"a"})
    assert score_vectors([1, 2], [1, 2]) == {"mae": 0, "rmse": 0, "r2": 1}


def test_component_bootstrap_weights_molecules():
    settings = {"replicates": 10_000, "seed": 2027, "quantiles": [0.025, 0.975]}
    result = bootstrap({"a": -3, "b": 3, "c": 3}, {"a": "x", "b": "y", "c": "y"}, settings)
    assert result["point"] == 1
    assert (result["lower"], result["upper"]) == (-3, 3)
    assert (result["molecules"], result["components"]) == (3, 2)


def write(path, data):
    path.write_bytes(data)
    return digest(data)


def test_freeze_checks_expected_hash_code_and_artifact(tmp_path):
    artifact = tmp_path / "fake.pt"
    code = tmp_path / "evaluating.py"
    record = {"status": "frozen", "schema_version": "1", "split": {"pin": "fixture"},
              "fits": [{"artifact": artifact.name, "artifact_sha256": write(artifact, b"model")}],
              "code_sha256": {code.name: write(code, b"code")}, "protocol_sha256": {},
              "inference": {"file_sha256": {}}}
    frozen_sha = write(tmp_path / FROZEN, json_bytes(record))
    assert verify_frozen(tmp_path, frozen_sha, record["split"], root=tmp_path) == record
    with pytest.raises(ValueError, match="SHA-256"):
        verify_frozen(tmp_path, "wrong", record["split"], root=tmp_path)
    code.write_bytes(b"changed")
    with pytest.raises(ValueError, match="code_sha256"):
        verify_frozen(tmp_path, frozen_sha, record["split"], root=tmp_path)
    code.write_bytes(b"code")
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_frozen(tmp_path, frozen_sha, record["split"], root=tmp_path)


def test_score_requires_seal_uses_id_join_and_writes_aggregate_only(tmp_path):
    inputs = {"id-a": "CC", "id-b": "CCC", "id-c": "CO"}
    checkpoint_ids = ["ridge_descriptors", "mpnn-11", "mpnn-23", "mpnn-47"]
    labels_path = tmp_path / "future-labels.tsv"
    labels_blob = tsv_bytes(("id", "canonical_smiles", "logS"),
                            [("id-c", "CO", -1), ("id-b", "CCC", 2), ("id-a", "CC", 0)])
    protocol = {"final_seeds": [11, 23, 47], "metrics_atol": 1e-12, "timing": {},
                "devices": {"ridge_descriptors": "cpu", "mpnn": "cuda"},
                "similarity_bands": [0.0, 0.4, 0.6, 0.8, 1.0],
                "bootstrap": {"replicates": 10_000, "seed": 2027, "quantiles": [0.025, 0.975]}}
    record = {
        "protocol": protocol, "split": {"folds": {"test": {"rows": 3, "membership_sha256": digest_ids(inputs)}}},
        "expected_test": {"components": 3, "file_sha256": {"held_out/test_labels.tsv": digest(labels_blob)}},
        "selection": {"classical_reference": "ridge_descriptors"}, "serving": "mpnn-11",
        "inference": {"measurements": []}, "fits": [
            {"family": name.split("-")[0], "seed": int(name.split("-")[1]) if "-" in name else None,
             "value": 1.0, "validation": {"mae": 1.0}, "training": {}} for name in checkpoint_ids],
    }
    with pytest.raises(FileNotFoundError, match=SEAL):
        score_once(tmp_path, record, "freeze", "seal", inputs, labels_path)
    assert not (tmp_path / EVENT).exists()
    files = {}
    for name in checkpoint_ids:
        rows = [("id-b", 3), ("id-a", 0)] if name.startswith("ridge") else [("id-b", 2), ("id-a", 0), ("id-c", 1)]
        fail = {"id-c": {"kind": "nonfinite", "reason": "synthetic"}} if name.startswith("ridge") else {}
        preds, failures = f"{name}.tsv", f"{name}-failures.json"
        files[name] = {preds: write(tmp_path / preds, tsv_bytes(("id", "predicted_logS"), rows)),
                       failures: write(tmp_path / failures, json_bytes(fail))}
    diag = tsv_bytes(("id", "component_id", "max_train_tanimoto"),
                     [("id-a", "a", 0.4), ("id-b", "b", 0.6), ("id-c", "c", 1.0)])
    seal = {"status": "sealed", "frozen_sha256": "freeze", "files": files, "receipts": {},
            "diagnostics_sha256": write(tmp_path / DIAGNOSTICS, diag), "test_rows": 3,
            "common_rows": 2, "common_membership_sha256": digest_ids(["id-a", "id-b"])}
    seal_sha = write(tmp_path / SEAL, json_bytes(seal))
    with pytest.raises(ValueError, match="SHA-256"):
        score_once(tmp_path, record, "freeze", "wrong", inputs, labels_path)
    assert not (tmp_path / EVENT).exists()
    altered = tmp_path / "mpnn-11.tsv"
    valid = altered.read_bytes()
    altered.write_bytes(valid + b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        score_once(tmp_path, record, "freeze", seal_sha, inputs, labels_path)
    assert not (tmp_path / EVENT).exists()
    altered.write_bytes(valid)
    labels_path.write_bytes(labels_blob)
    result = score_once(tmp_path, record, "freeze", seal_sha, inputs, labels_path)
    exported = json.loads(result.read_bytes())
    assert exported["schema_version"] == "1"
    assert exported["coverage"] == {"test_rows": 3, "common_rows": 2, "test_components": 3,
                                    "excluded_from_common": 1, "successful_predictions": 11,
                                    "prediction_failures": 1}
    assert exported["held_out_first_by_mean_mae"] == "mpnn"
    assert exported["paired_uncertainty"]["point"] == -0.5
    assert exported["similarity_bands"][-1]["test_rows"] == 1
    assert exported["models"]["ridge_descriptors"]["aggregate"]["mae"]["sample_sd"] is None
    assert all(key not in result.read_text() for key in inputs)
    with pytest.raises(ValueError, match="already exists"):
        score_once(tmp_path, record, "freeze", seal_sha, inputs, labels_path)
