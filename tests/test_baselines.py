import csv
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors

from molprop.baselines import MODEL_IDS, estimator, inputs, metrics, prediction_vector, train, verify
from molprop.data import digest, json_bytes
from molprop.development import load_development
from molprop.features import featurize, require_finite_training
from molprop.split import digest_ids
from molprop.structures import parse_smiles


BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs/baselines.toml"


@pytest.fixture
def development(tmp_path):
    directory = tmp_path / "development"
    directory.mkdir()
    manifest = {
        "status": "passed", "source": {"sha256": "fixture"}, "preprocessing_version": "1",
        "split_version": "1", "seed": 42, "dependencies": {"python": "reference"},
        "folds": {}, "file_sha256": {},
    }
    freeze = {"source_sha256": "fixture", "preprocessing_version": "1", "split_version": "1",
              "seed": 42, "reference_environment": manifest["dependencies"], "folds": {}}
    folds = {
        "train": [("b", "CCO", -1), ("a", "CC", -3), ("c", "CCC", -2)],
        "validation": [("z", "CCN", 1), ("x", "CCCC", -4)],
        "test": [("held-out-id", "", None)],
    }
    for fold, rows in folds.items():
        membership = digest_ids(row[0] for row in rows)
        manifest["folds"][fold] = {"molecules": len(rows), "membership_sha256": membership}
        freeze["folds"][fold] = {"rows": len(rows), "membership_sha256": membership}
        if fold != "test":
            body = "".join(f"{i}\t{s}\t{y}\n" for i, s, y in rows)
            payload = ("id\tcanonical_smiles\tlogS\n" + body).encode()
            name = f"{fold}.tsv"
            (directory / name).write_bytes(payload)
            freeze["folds"][fold]["tsv_sha256"] = manifest["file_sha256"][name] = digest(payload)
    manifest_data = json_bytes(manifest)
    (directory / "manifest.json").write_bytes(manifest_data)
    freeze["manifest_sha256"] = digest(manifest_data)
    return directory, freeze


@pytest.mark.parametrize("change", ["altered", "swapped", "manifest"])
def test_hash_mismatch(development, change):
    directory, freeze = development
    train_path, val_path = (directory / name for name in ("train.tsv", "validation.tsv"))
    if change == "altered":
        train_path.write_bytes(train_path.read_bytes().replace(b"-3", b"-9"))
    elif change == "swapped":
        train_data, validation_data = train_path.read_bytes(), val_path.read_bytes()
        train_path.write_bytes(validation_data)
        val_path.write_bytes(train_data)
    else:
        with (directory / "manifest.json").open("ab") as handle:
            handle.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_development(directory, freeze)


def test_structure_features_order_shape_and_repeatability():
    smiles = "C[C@H](O)F"
    mol = parse_smiles(smiles)
    feature = featurize([("example", smiles), ("enantiomer", "C[C@@H](O)F")])
    expected = [
        Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
        rdMolDescriptors.CalcNumHBD(mol), rdMolDescriptors.CalcNumHBA(mol),
        rdMolDescriptors.CalcNumRotatableBonds(mol), rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
    ]
    assert feature.descriptors.shape == (2, 8)
    assert feature.combined.shape == (2, 2056)
    np.testing.assert_array_equal(feature.descriptors[0], expected)
    np.testing.assert_array_equal(feature.combined[:, :8], feature.descriptors)
    bits = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    np.testing.assert_array_equal(feature.combined[0, 8:], bits.GetFingerprintAsNumPy(mol))
    assert not np.array_equal(feature.combined[0, 8:], feature.combined[1, 8:])
    np.testing.assert_array_equal(feature.combined[:1], featurize([("same", smiles)]).combined)
    with pytest.raises(ValueError, match="bad-id.*SMILES"):
        featurize([("bad-id", "C(")])


def test_preprocessing_is_fit_on_training_only():
    config = tomllib.loads(BASE_CONFIG.read_text())
    train_x = np.tile([[1.0], [3.0], [np.nan]], (1, 8))
    validation_x = np.tile([[100.0], [np.nan]], (1, 8))
    labels = [-1, 2, 4]
    require_finite_training(train_x)
    with pytest.raises(ValueError, match="molecular_weight"):
        require_finite_training(np.full((3, 8), np.nan))
    ridge = estimator("ridge_descriptors", config).fit(train_x, labels)
    ridge.predict(validation_x)
    np.testing.assert_array_equal(ridge.named_steps["imputer"].statistics_, [2] * 8)
    np.testing.assert_array_equal(ridge.named_steps["scaler"].mean_, [2] * 8)
    config["models"]["xgb_morgan_descriptors"]["n_estimators"] = 2
    xgb = estimator("xgb_morgan_descriptors", config)
    xgb.fit(np.column_stack((train_x, np.zeros((3, 2048)))), labels)
    xgb.predict(np.column_stack((validation_x, np.ones((2, 2048)))))
    np.testing.assert_array_equal(xgb.named_steps["descriptors"].named_transformers_["imputer"].statistics_, [2] * 8)


def test_training_median_and_metrics():
    config = tomllib.loads(BASE_CONFIG.read_text())
    dataset = featurize([("a", "CC"), ("b", "CCC")])
    x = inputs("train_median", dataset)
    fitted = estimator("train_median", config).fit(x, [-2, 4])
    np.testing.assert_array_equal(fitted.predict(x), [1, 1])
    assert metrics([0, 2], [1, 1]) == {"mae": 1.0, "rmse": 1.0, "r2": 0.0}
    assert metrics([0, 2], [3, 3]) == {"mae": 2.0, "rmse": pytest.approx(5**0.5), "r2": -4.0}
    assert metrics([2, 2], [2, 2])["r2"] is None
    with pytest.raises(ValueError, match="shape"):
        prediction_vector("example", [1.0], 2)


def test_fixture_run_and_reload_align_by_id(development, tmp_path):
    directory, freeze = development
    assert sorted(p.name for p in directory.iterdir()) == ["manifest.json", "train.tsv", "validation.tsv"]
    folds = load_development(directory, freeze)
    config = tomllib.loads(BASE_CONFIG.read_text())
    config["models"]["xgb_morgan_descriptors"]["n_estimators"] = 2
    output = tmp_path / "run"
    train(config, freeze, folds, output)
    path = output / "validation_predictions.tsv"
    lines = path.read_bytes().splitlines(keepends=True)
    assert list(csv.DictReader(path.read_text().splitlines(), delimiter="\t"))[0]["id"] == "x"
    # Pure row ordering may vary in a separately generated prediction artifact.
    path.write_bytes(lines[0] + b"".join(reversed(lines[1:])))
    metadata_path = output / "metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    metadata["file_sha256"][path.name] = digest(path.read_bytes())
    metadata_path.write_bytes(json_bytes(metadata))
    result = verify(config, freeze, folds, output)
    assert result["status"] == "passed"
    assert result["validation_rows"] == 2
    for model in MODEL_IDS:
        assert result["models"][model]["max_abs_reload_difference"] == 0
    path.write_bytes(lines[0] + lines[1] * 2)
    metadata["file_sha256"][path.name] = digest(path.read_bytes())
    metadata_path.write_bytes(json_bytes(metadata))
    with pytest.raises(ValueError, match="duplicate prediction ID"):
        verify(config, freeze, folds, output)
