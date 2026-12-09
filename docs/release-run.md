# MolProp Studio CPU release v0.1.0

This archive contains the four frozen serving checkpoints, the pinned manifest, an aggregate benchmark JSON, and the compiled frontend. Use the matching [v0.1.0 source](https://github.com/srthota11-byte/molecular-property-prediction/tree/v0.1.0). The archive requires the matching Python application package and its locked dependencies or the CPU Docker image built from that source. No GPU, dataset, hosted inference service, or database is required.

## Verify and run

Compare the ZIP's SHA-256 with the checksum listed on the release. From the source checkout, verify and extract into a new directory:

```sh
python scripts/release_cpu.py verify molprop-studio-cpu-v0.1.0.zip --sha256 <release-sha256> --extract cpu-release
```

In a fresh Python 3.12 virtual environment, install the official platform-specific CPU Torch wheel and the pinned dependencies. From the matching source checkout, run these commands using the virtual environment's Python:

```sh
python -m pip install --only-binary=:all: --no-deps -r requirements-graph-linux.txt
python -m pip install --only-binary=:all: -r requirements-app.txt
python -m pip install --no-build-isolation --no-deps .
python -m pip check
python -m molprop.app --bundle cpu-release/serving --frontend cpu-release/site
```

Alternatively, with Docker on amd64 and the verified release extracted to an absolute path:

```sh
docker build --platform linux/amd64 -t molprop-studio:0.1.0 .
docker run --rm -p 127.0.0.1:8000:8000 \
  --mount type=bind,src=/absolute/path/to/cpu-release/serving,dst=/serving,readonly molprop-studio:0.1.0
```

Open [the local app](http://127.0.0.1:8000). Try `CCO` or the built-in examples. Predictions estimate structure-based aqueous solubility in log₁₀(mol/L). Experimental conditions can affect actual solubility.

The project code and checkpoints have no open license grant. Dataset attribution and terms are separate. The TDC distribution of AqSolDB is CC BY 4.0. The original AqSolDB Dataverse deposit v1.0 is CC0 1.0. See the source README for preprocessing and attribution, and `site/third-party-notices.txt` for the bundled frontend dependencies.
