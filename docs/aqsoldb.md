# AqSolDB data contract

## Source and attribution

TDC ADME `Solubility_AqSolDB` uses Harvard Dataverse [file 4259610](https://dataverse.harvard.edu/api/access/datafile/4259610). The pin in `configs/aqsoldb.toml` covers 852,658 bytes, SHA-256 `0b593f7b55abbe477ba4284aefd7b5450551f4ed21ac4aed80a097931141c9a4`, and 9,982 data rows under the UTF-8 TSV header `Drug_ID<TAB>Drug<TAB>Y`. The `Drug_ID` field is source metadata and may be a compound name. `Drug` is SMILES and `Y` is log10(aqueous solubility / (mol/L)). Labels retain the original numerical scale. TDC lists its distribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [TDC dataset and license listing](https://tdcommons.ai/single_pred_tasks/adme/#solubility-aqsoldb)

Sorkun, M. C., Khetan, A. and Er, S. (2019), “AqSolDB, a curated reference set of aqueous solubility and 2D descriptors for a diverse set of compounds,” *Scientific Data* 6, 143. The original Harvard Dataverse deposit v1.0, file 3407241, is under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The provenance comparison uses the original deposit for row-ordered checks only. Pipeline inputs and labels come from the pinned TDC distribution. [Original paper](https://doi.org/10.1038/s41597-019-0151-1) · [Original deposit](https://doi.org/10.7910/DVN/OVHAW8)

## CPU setup

Use CPython 3.12 and a native 64-bit interpreter with compatible PyPI wheels. The dependency list pins the runtime, test, and package build dependencies. Tabular I/O uses Python's standard library. No GPU is required.

Windows PowerShell, tested on x86-64 with Python 3.12.10.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip download --only-binary=:all: --dest wheelhouse -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-index --find-links wheelhouse -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

Linux, tested on Ubuntu 26.04.1 LTS x86-64 under WSL with Python 3.12.16. The RDKit Linux wheel requires glibc 2.28 or newer. Use these commands from a Linux checkout. In a shared Windows and WSL checkout, use platform-specific directories such as `.venv-linux` and `wheelhouse-linux`.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip download --only-binary=:all: --dest wheelhouse -r requirements.txt
.venv/bin/python -m pip install --no-index --find-links wheelhouse -r requirements.txt
.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

For macOS CPU setup, install a native Python 3.12 matching the machine architecture and use the Linux shell commands. Use an empty, platform-specific wheel directory. The `--only-binary` step checks wheel availability on that OS and macOS version. macOS execution is unverified. [RDKit 2025.9.6 wheels](https://pypi.org/project/rdkit/2025.9.6/#files)

## Commands and local artifacts

Use the environment's Python executable in place of `python`. Paths in the TOML are relative to the config file. CLI path arguments are relative to the current directory.

```sh
python -m molprop.data fetch --config configs/aqsoldb.toml
python -m molprop.data prepare --config configs/aqsoldb.toml
python -m molprop.data audit --config configs/aqsoldb.toml
python -m molprop.data prepare --config configs/aqsoldb.toml --output-dir data/rebuild-clean
python -m molprop.data audit --config configs/aqsoldb.toml --output-dir data/rebuild-clean
```

`fetch` verifies bytes before checking schema, verifies any cache hit, and writes the validated download atomically. It uses a 30-second network timeout and reads at most the pinned size plus one byte. Use `--refresh` to force a download or `--local-file <path>` for exact TDC bytes obtained separately. A size, hash, or schema failure leaves an existing cache intact. The cache is `data/raw/solubility_aqsoldb.tsv` and its `.retrieval.json` sidecar contains the acquisition method and UTC timestamp. For an existing cache without a valid receipt, the historical retrieval time is unknown.

`prepare` verifies the cache and writes files atomically, with the manifest written last. Use separate output directories for concurrent runs. `audit` independently rebuilds the expected bytes from the verified cache and checks the saved files against them. Missing or altered outputs get an `audit_failure.json` record. A successful byte comparison removes that record. CLI exit codes are 0 for success, 1 for input or artifact errors, and 2 for a blocked split. A blocked split is emitted for review and includes explicit reasons in its manifest.

| Path under `data/processed/` | Contents |
| --- | --- |
| `train.tsv`, `validation.tsv` | `id`, `canonical_smiles`, `logS` |
| `test_inputs.tsv` | `id`, `canonical_smiles` |
| `held_out/test_labels.tsv` | `id`, `canonical_smiles`, `logS` |
| `private/source_rows.jsonl` | One record per 1-based source data row in original order, with `Drug_ID`, raw SMILES, raw target text, disposition, and molecule ID or grouping error where relevant |
| `private/retained_groups.jsonl` | One record per retained molecule, with fold, SMILES, target, both grouping keys, component ID, member row indices, multiplicity, distinct-label count, and conflicting-member count |
| `manifest.json` | Source pin, environment and policy versions, row accounting, group and fold counts, largest components, overlaps, gates, and SHA-256 hashes |
| `provenance/comparison.json`, `provenance/discrepancies.jsonl` | One-time source comparison aggregates and row details requiring review |

TSVs, JSON, and JSONL use UTF-8 and LF. Fold files and the retained audit sort by molecule ID. JSON keys sort lexically. Floats use round-trip decimal text and negative zero is normalized to zero. Retrieval timestamps live in the raw sidecar and are excluded from all deterministic outputs. Source-row audits intentionally track input row order.

For the one-time provenance audit, save [original file 3407241](https://dataverse.harvard.edu/api/access/datafile/3407241) locally and run:

```sh
python -m molprop.data audit --config configs/aqsoldb.toml --original-file data/provenance/aqsoldb-original.tab
```

The audit compares row order for target alignment at absolute tolerance `1e-12`, exact SMILES cell text, and canonical isomeric structure for pairs RDKit can parse. It uses the preprocessing parser and canonicalization, including removal of atom mapping, but skips model eligibility filters and split normalization. Canonical disagreements, parse failures, and target disagreements enter the local discrepancy file. The comparison exit code reflects command execution. Its `review_required` field flags recorded discrepancies for human review.

## Structure policy v1

1. Verify the byte pin, exact header, field count, and total row count. Read Dataverse TSV strings by removing one outer quote pair while preserving embedded literal quotes. Trim surrounding whitespace for chemical parsing and keep the raw cell value in the audit.
2. Give every row a disposition. The first applicable exclusion wins in this order: blank SMILES, unsanitizable SMILES, missing or nonfinite target, disconnected structure, and no carbon. Single-fragment charged compounds are eligible. Sanitization uses RDKit and the complete field must be a plain SMILES.
3. Clear atom mapping and generate canonical isomeric SMILES, retaining formal charge, stereochemistry, and isotopes. The molecule ID is `mol-` plus the full SHA-256 of this UTF-8 string. Merge exact canonical duplicates using the median of their supplied logS values. Keep all finite extremes. The earliest source row represents each retained group in the row accounting. The rest are counted as merged. A conflicting group has two or more distinct numerical labels. Its conflicting-member count is multiplicity minus the frequency of the modal label.
4. Build a split-only identity from a copy of the model structure. Remove stereo, clear isotopes, remove ordinary explicit hydrogens, run RDKit `ChargeParent`, enumerate tautomers with RDKit defaults, and select the canonical tautomer. Serialize canonical non-isomeric SMILES. The model structure and target keep their input representation. A failure to produce either split key, including incomplete tautomer enumeration, excludes all candidate members of the exact canonical group and records the error in the row audit. RDKit is pinned to the 2025.9.6 distribution, reported internally as `2025.09.6`.

## Split policy v1

Generate a canonical achiral Bemis–Murcko scaffold from each cyclic model molecule and namespace it with `cyclic:`. For acyclic molecules, apply RDKit `MakeScaffoldGeneric` to the whole model molecule and namespace its canonical topology with `acyclic:`. Build connected components using either equal scaffold/topology or equal split-only identity, including transitive links.

Sort components by descending molecule count. Break size ties by SHA-256 over `42\n` followed by the sorted member IDs, each followed by a LF. Component IDs use the same membership representation without the seed prefix. For each component, choose the fold with the largest count deficit, calculated as its exact proportional target minus its current molecule count. Ties follow train, validation, then test. The targets are 70%, 10%, and 20%. Fold membership hashes use the same sorted-ID and LF representation as component IDs. Assignment uses molecule grouping and counts independently of target values.

The audit requires every retained molecule exactly once and zero overlap across each fold pair for canonical identity, split identity, scaffold/topology key, and component ID. Empty folds or an absolute size deviation greater than five percentage points block split approval.

## Evaluation freeze and research scope

After planner review, freeze the approved manifest hash, source pin, policy versions, and the exact environment used. Save the manifest and split inputs in a versioned experiment record and rerun `audit` before a later phase consumes them. Hand only the train and validation TSVs to development jobs. Keep the holdout labels, raw cache and both private audits with the evaluation custodian because these files can expose held-out labels. Use validation for model and parameter choices, evaluate on the frozen test fold once the evaluation protocol is fixed, and record the train, validation, and test membership hashes with results. A changed pin, policy, or membership requires review and a new evaluation freeze.

The split controls leakage for the declared keys. Close analogs may still span folds and RDKit's charge and tautomer rules are heuristic. Grouping can yield size imbalance, and the assignment does not balance labels. A median can hide disagreement between source measurements. AqSolDB combines measurements from different sources and experimental conditions. This phase establishes a research benchmark and ends after the split and its audit.
