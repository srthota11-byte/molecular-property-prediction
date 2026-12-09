# Phase 2 graph environment and run guide

Keep the graph environment separate from the Phase 0 and Phase 1 environments. Each graph install uses Python 3.12 and the base requirements plus pinned graph packages. PyG uses native PyTorch operations. The setup requires no PyG extension wheels.

Windows PowerShell with the official CUDA 12.6 build:

```powershell
py -3.12 -m venv .venv-graph
$p = '.venv-graph/Scripts/python.exe'
& $p -m pip install --only-binary=:all: --no-deps -r requirements-graph-windows.txt
& $p -m pip install --only-binary=:all: -r requirements-graph.txt
& $p -m pip install --no-build-isolation --no-deps -e .
& $p -m pip check
& $p -m pytest -q tests/test_data.py tests/test_graph.py
& $p -m molprop.graph_train smoke --device cuda --output runs/phase2-smoke-cuda.json
```

Linux with the official CPU build:

```sh
python3.12 -m venv .venv-graph-linux
.venv-graph-linux/bin/python -m pip install --only-binary=:all: --no-deps -r requirements-graph-linux.txt
.venv-graph-linux/bin/python -m pip install --only-binary=:all: -r requirements-graph.txt
.venv-graph-linux/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv-graph-linux/bin/python -m pip check
.venv-graph-linux/bin/python -m pytest -q tests/test_data.py tests/test_graph.py
.venv-graph-linux/bin/python -m molprop.graph_train smoke --device cpu --output runs/phase2-smoke-cpu.json
```

An explicit CUDA request fails if the installed build and device cannot run CUDA. The CPU fixture suite uses synthetic inputs. [PyTorch previous versions and installation](https://pytorch.org/get-started/previous-versions/) · [PyG 2.7 installation](https://pytorch-geometric.readthedocs.io/en/2.7.0/install/installation.html)

## Development commands

Use the approved three files in `data/dev-phase1` and an unused output directory for each seed. Use the graph environment's Python below and run once per seed (11, 23, and 47). The diagnostic uses only the 16 training rows with the lowest lexicographic IDs, with dropout disabled. Run verification separately in a fresh process with the training device and environment.

```sh
python -m molprop.graph_train diagnose --config configs/mpnn-diagnostic.toml --data-dir data/dev-phase1 --device cuda --seed 11 --output-dir runs/phase2-local-diagnostic
python -m molprop.graph_train train --config configs/mpnn.toml --data-dir data/dev-phase1 --device cuda --seed 11 --output-dir runs/phase2-local-seed-11
python -m molprop.graph_train verify --config configs/mpnn.toml --data-dir data/dev-phase1 --device cuda --run-dir runs/phase2-local-seed-11
```

The train and verify commands use the same approval hashes as Phase 1. Verification recomputes metrics by joining saved predictions with the validation TSV by molecule ID, then compares a reconstructed model's predictions on the training device and on CPU. The test membership hash comes from the approved manifest.

## Graph and model contract

The graph builder uses Phase 0 sanitization and canonical isomeric SMILES. It keeps the full canonical structure and formal charges. Every atom and edge feature uses a fixed FP32 schema. The complete ordered vocabularies are stored in code and written into each run's metadata.

- Atom categorical fields are atomic number (1–118), formal charge (−4 through +4), RDKit degree (0–8), total hydrogens including explicit neighbors (0–8), RDKit chiral tag, and CIP code where assigned. Numerical fields are aromaticity, ring membership, and isotope mass number divided by 256. An unspecified isotope is 0.
- Bond categorical fields are bond type and RDKit stereochemistry. Numerical fields are conjugation and ring membership. Dative, zero-order, and higher-order types listed in the schema have their own slots. Each categorical field has a trailing unknown slot for values outside its vocabulary.
- A bond contributes adjacent begin-to-end and end-to-begin edges with identical bond features. A bondless graph has `edge_index` shape `(2, 0)` and `edge_attr` shape `(0, bond_width)`. The graph builder returns graphs with molecule IDs. Only the supervised path attaches FP32 labels.
- Atom and bond linear encoders feed three width-128 edge-conditioned layers. Each layer applies a message MLP to source state and bond embedding, sums incoming messages, then applies an update MLP with a residual connection and layer normalization. The head sees mean atom state and `log1p` of atom count. Training dropout is 0.1 on residual updates and in the regression head.
- The fixed FP32 preset uses AdamW at learning rate 0.001 and weight decay 0.0001, Smooth L1 with beta 1.0, batch size 64, zero loader workers, up to 100 epochs, and validation MAE patience 12. Strict improvement replaces the best checkpoint and preserves the earliest exact tie. Python, NumPy, Torch, CUDA, and shuffle generator seeds are set per run. Torch deterministic algorithms are required, TF32 is disabled, and the cuBLAS workspace defaults to `:4096:8`.

## Local output and reuse

Each full run writes `best.pt`, `history.json`, `validation_predictions.tsv`, and `metadata.json`. The verifier writes `verification.json` with metric and prediction comparison evidence, including failed tolerance checks. Reload uses an FP32 absolute tolerance of `1e-6` and relative tolerance of `1e-6` on the training device. CPU parity against saved CUDA predictions uses absolute tolerance `1e-4` and relative tolerance `1e-5`.

For CPU predictions from a trusted project checkpoint, use the label-free path:

```python
from molprop.graphs import graph, load_checkpoint, predict

model = load_checkpoint("runs/phase2-local-seed-11/best.pt")
predictions = predict(model, [graph("example", "CCO")], batch_size=64)
```

`load_checkpoint` loads tensors with `weights_only=True` on CPU and reconstructs the architecture recorded with the state dictionary. Predictions preserve molecule IDs. Use the pinned environment for the reported parity checks.
