import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch_geometric.data import Batch

from molprop.data import digest, json_bytes
from molprop.development import load_development
from molprop.graphs import ATOM_WIDTH, BOND_WIDTH, MPNN, graph, load_checkpoint, predict
from molprop.graph_train import save_checkpoint, train, verify
from molprop.split import digest_ids


ARCH = {"hidden": 128, "layers": 3, "dropout": 0.1}


def test_graph_determinism_reverse_edges_and_bondless():
    first = graph("a", "C/C=C/C")
    same = graph("a", "C/C=C/C")
    assert first.x.shape == (4, ATOM_WIDTH)
    assert first.edge_index.shape == (2, 6)
    assert torch.equal(first.x, same.x)
    assert torch.equal(first.edge_index, same.edge_index)
    assert torch.equal(first.edge_attr, same.edge_attr)
    assert not torch.equal(first.edge_attr[0], first.edge_attr[2])
    assert torch.equal(first.edge_index[:, ::2], first.edge_index.flip(0)[:, 1::2])
    assert torch.equal(first.edge_attr[::2], first.edge_attr[1::2])
    atom_order_a = graph("a", "OC(C)=O")
    atom_order_b = graph("b", "CC(=O)O")
    for name in ("x", "edge_index", "edge_attr"):
        assert torch.equal(atom_order_a[name], atom_order_b[name])
    lone = graph("ion", "[Na+]")
    assert lone.x.shape == (1, ATOM_WIDTH)
    assert lone.edge_index.shape == (2, 0)
    assert lone.edge_attr.shape == (0, BOND_WIDTH)
    assert "y" not in lone
    with pytest.raises(ValueError, match="bad.*SMILES"):
        graph("bad", "C(")


def test_batch_forward_backward_and_node_reindexing():
    torch.manual_seed(7)
    molecule = graph("original", "CC(=O)O")
    lone = graph("ion", "[NH4+]")
    batch = Batch.from_data_list([molecule, lone])
    assert batch.molecule_id == ["original", "ion"]
    model = MPNN(**ARCH)
    prediction = model(batch)
    assert prediction.shape == (2,)
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    gradient = model.layers[0].message_mlp[0].weight.grad
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
    perm = torch.tensor([2, 0, 3, 1])
    reindexed = molecule.clone()
    reindexed.x = molecule.x[perm]
    reindexed.edge_index = torch.argsort(perm)[molecule.edge_index]
    model.eval()
    with torch.inference_mode():
        a = model(batch)
        b = model(Batch.from_data_list([reindexed, lone]))
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(model(Batch.from_data_list([lone]))).all()


def test_checkpoint_cpu_parity(tmp_path):
    model = MPNN(**ARCH)
    graphs = [graph("first", "CC"), graph("second", "C")]
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, model, ARCH)
    a = predict(model, graphs, torch.device("cpu"), 2)
    b = predict(load_checkpoint(checkpoint), graphs, torch.device("cpu"), 2)
    assert a == b
    assert list(b) == ["first", "second"]


def test_three_file_staging_boundary(tmp_path):
    stage = tmp_path / "staged"
    stage.mkdir()
    freeze = {"source_sha256": "fixture", "seed": 42, "preprocessing_version": "1",
              "split_version": "1", "reference_environment": {}, "folds": {}}
    manifest = {"status": "passed", "source": {"sha256": "fixture"}, "seed": 42,
                "preprocessing_version": "1", "split_version": "1", "dependencies": {},
                "folds": {}, "file_sha256": {}}
    for fold, smiles in (("train", "CC"), ("validation", "CCO"), ("test", None)):
        membership = digest_ids([fold])
        manifest["folds"][fold] = {"molecules": 1, "membership_sha256": membership}
        freeze["folds"][fold] = {"rows": 1, "membership_sha256": membership}
        if smiles:
            name = f"{fold}.tsv"
            data = f"id\tcanonical_smiles\tlogS\n{fold}\t{smiles}\t-1.0\n".encode()
            (stage / name).write_bytes(data)
            manifest["file_sha256"][name] = freeze["folds"][fold]["tsv_sha256"] = digest(data)
    data = json_bytes(manifest)
    (stage / "manifest.json").write_bytes(data)
    freeze["manifest_sha256"] = digest(data)
    assert set(p.name for p in stage.iterdir()) == {"manifest.json", "train.tsv", "validation.tsv"}
    folds = load_development(stage, freeze)
    config = {
        "model": ARCH,
        "training": {"lr": 0.001, "weight_decay": 0.0001, "beta": 1.0, "batch_size": 1,
                     "num_workers": 0, "cpu_threads": 2, "max_epochs": 1, "patience": 1},
        "verification": {"same_device_atol": 1e-6, "same_device_rtol": 1e-6,
                         "cpu_atol": 1e-4, "cpu_rtol": 1e-5, "metrics_atol": 1e-12},
    }
    output = tmp_path / "run"
    device = torch.device("cpu")
    result = train(config, freeze, folds, device, 11, output)
    assert result["best_epoch"] == 1
    assert result["validation_metrics"]["r2"] is None
    assert (output / "validation_predictions.tsv").read_text().splitlines()[1].startswith("validation\t")
    result = verify(config, freeze, folds["validation"], device, output)
    assert result["passed"] and result["validation_rows"] == 1
