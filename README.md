# MolProp Studio

**Predict aqueous solubility from molecular structure.** MolProp Studio combines a local CPU prediction app with a reproducible benchmark on AqSolDB. Paste a SMILES string, inspect its RDKit 2D depiction, compare four frozen models, or upload a CSV and export the results.

[Benchmark dashboard](https://srthota11-byte.github.io/molecular-property-prediction/) · [CPU release](https://github.com/srthota11-byte/molecular-property-prediction/releases/latest) · [Walkthrough](https://srthota11-byte.github.io/molecular-property-prediction/#walkthrough) · [Release verification](docs/phase-5-report.md)

![MolProp Studio compares two model predictions for aspirin, with an RDKit structure preview](docs/public/preview.png)

## Run the CPU release

Check out the [v0.1.0 source tag](https://github.com/srthota11-byte/molecular-property-prediction/tree/v0.1.0) and download the ZIP and checksum from the [matching release](https://github.com/srthota11-byte/molecular-property-prediction/releases/tag/v0.1.0). From that checkout, set the published SHA-256 and verify the ZIP before extracting it into a new directory.

```sh
RELEASE_SHA256='replace-with-the-sha256-from-the-release'
python scripts/release_cpu.py verify molprop-studio-cpu-v0.1.0.zip --sha256 "$RELEASE_SHA256" --extract cpu-release
```

For the pinned native CPU setup, use Python 3.12 on x86-64 Linux. Create and activate a virtual environment and run these commands with its Python executable. The Docker instructions below target linux/amd64.

```sh
python -m pip install --only-binary=:all: --no-deps -r requirements-graph-linux.txt
python -m pip install --only-binary=:all: -r requirements-app.txt
python -m pip install --no-build-isolation --no-deps .
python -m pip check
python -m molprop.app --bundle cpu-release/serving --frontend cpu-release/site
```

Open [the local app](http://127.0.0.1:8000). Try aspirin, caffeine, or ethanol. Choose multiple models to compare results. CSV uploads accept UTF-8, require a `smiles` column, and allow an optional `id` column. The app supports 500 rows and 256 KiB per upload, with up to 256 RDKit atoms and 2,048 SMILES characters per structure. It preserves duplicate rows and exports displayed results with spreadsheet formula safeguards.

For Docker on amd64, build from the matching checkout and substitute the absolute path to the extracted serving directory. The image builds its frontend from the lockfile.

```sh
docker build --platform linux/amd64 -t molprop-studio:0.1.0 .
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount type=bind,src=/absolute/path/to/cpu-release/serving,dst=/serving,readonly molprop-studio:0.1.0
```

The [archive guide](docs/release-run.md) also documents the verification procedure. The app starts with the four trusted checkpoints and sanitized benchmark in the release bundle. Startup verifies the artifact bytes before deserialization.

## Benchmark

The project retained **8,742 molecules** on a frozen scaffold-aware split (6,120 train, 874 validation, 1,748 test). All eight fitted predictors covered all 1,748 held-out molecules. Metrics use the original target `log10(aqueous solubility / (mol/L))`.

| Model | Test MAE ↓ | Test RMSE ↓ | Test R² ↑ |
| --- | ---: | ---: | ---: |
| XGBoost | **0.764002** | **1.054234** | **0.796426** |
| MPNN | 0.767744 | 1.060613 | 0.793941 |
| Ridge | 1.106385 | 1.602705 | 0.529513 |
| Train median | 1.902218 | 2.406906 | −0.061106 |

**XGBoost led by held-out mean MAE.** The validation-selected serving default is **MPNN dropout 0.0, seed 11**. The paired MPNN − XGBoost MAE difference was +0.003742 log10 units with a 95% component-bootstrap interval of [−0.029676, +0.038130]. The interval spans zero.

The measured local MPNN SMILES-to-prediction pipeline ran at **1,502.8 molecules/sec** on an RTX 3060 at batch 128. This includes parsing, representation, batching, and device transfer and excludes file I/O and HTTP. The [dashboard](https://srthota11-byte.github.io/molecular-property-prediction/) shows seed variation, coverage, hardware, and timing boundaries. This is the project's AqSolDB benchmark with its own split and comparison protocol. The TDC leaderboard uses a separate protocol.

## Architecture and reproduction

```mermaid
flowchart LR
  A[Pinned AqSolDB TSV] --> B[RDKit validation and split]
  B --> C[Training and validation]
  C --> D[Frozen model artifacts]
  D --> E[FastAPI on CPU]
  E --> F[React prediction and CSV workspace]
  B --> G[Sealed benchmark protocol]
  C --> G
  G --> H[Aggregate benchmark JSON]
  H --> F
  H --> I[API-free GitHub Pages]
```

Start with the [data contract](docs/aqsoldb.md) for Python 3.12 setup and reproducibility. Preprocessing verifies the byte pin, rejects unsupported rows, canonicalizes isomeric SMILES, and merges exact duplicates by median supplied logS. Whole split components combine scaffold or acyclic topology and a conservative charge and tautomer identity. The seeded split operates on group sizes without using labels.

```sh
python -m molprop.data fetch --config configs/aqsoldb.toml
python -m molprop.data prepare --config configs/aqsoldb.toml
python -m molprop.data audit --config configs/aqsoldb.toml
```

Have the evaluation custodian copy only the approved manifest and train and validation TSVs to a development directory. See the [freeze record](configs/aqsoldb-freeze.toml), [graph environment](docs/graphs.md), and [Phase 3 protocol](docs/benchmark-protocol-v1.md).

```sh
python -m molprop.baselines train --config configs/baselines.toml --data-dir data/dev-phase1 --output-dir runs/baseline-repro
python -m molprop.baselines verify --config configs/baselines.toml --data-dir data/dev-phase1 --trusted-run-dir runs/baseline-repro
python -m molprop.graph_train train --config configs/mpnn.toml --data-dir data/dev-phase1 --device cuda --seed 11 --output-dir runs/mpnn-repro
python -m molprop.graph_train verify --config configs/mpnn.toml --data-dir data/dev-phase1 --device cuda --run-dir runs/mpnn-repro
```

Use [the fixed grid](configs/benchmark-v1.toml) and `molprop.benchmark_selection fit` and `select` for Phase 3 validation reproduction. The selection command reuses prior verified fits only when the pinned local records exist. The public release supplies the scored aggregate and serving checkpoints. Held-out data and private run records stay with the custodian.

For frontend development, run `npm --prefix frontend ci` and `npm --prefix frontend run dev` with the local API listening on port 8000. For CI parity in the CPU environment, run `python -m pytest -q --require-all` and `npm --prefix frontend run build`.

## Scope, attribution, and terms

This is a research and education project. Structure-only predictions omit experimental conditions such as pH, temperature, and solid form. The paired interval is conditional on the frozen split and fits, and throughput depends on the hardware and measurement boundary.

The ingested [TDC AqSolDB distribution](https://tdcommons.ai/single_pred_tasks/adme/#solubility-aqsoldb) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset originates from Sorkun, Khetan, and Er, *Scientific Data* 6, 143 (2019). The original Harvard Dataverse deposit v1.0 is [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The project changes are described above and in the data contract. [Paper](https://doi.org/10.1038/s41597-019-0151-1) · [Original deposit](https://doi.org/10.7910/DVN/OVHAW8)

The owner retains copyright in the project code and checkpoints where applicable. The project provides no open license for either. Dataset terms and third-party dependency licenses apply separately.
