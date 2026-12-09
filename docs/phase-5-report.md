# Phase 5 release report

Released **MolProp Studio v0.1.0** on December 9, 2026. The CPU release, API-free benchmark, and recorded walkthrough are public. The verified source tag points to `8690c9a8524422b3aaf8af697aba00d7fc35e1d0`. The release uses no paid infrastructure.

- [Public GitHub repository](https://github.com/srthota11-byte/molecular-property-prediction)
- [v0.1.0 CPU release](https://github.com/srthota11-byte/molecular-property-prediction/releases/tag/v0.1.0) · [ZIP](https://github.com/srthota11-byte/molecular-property-prediction/releases/download/v0.1.0/molprop-studio-cpu-v0.1.0.zip) · [SHA-256 sidecar](https://github.com/srthota11-byte/molecular-property-prediction/releases/download/v0.1.0/molprop-studio-cpu-v0.1.0.zip.sha256)
- [Public benchmark dashboard](https://srthota11-byte.github.io/molecular-property-prediction/) · [Benchmark JSON](https://srthota11-byte.github.io/molecular-property-prediction/benchmark-public.json)
- [Recorded walkthrough](https://srthota11-byte.github.io/molecular-property-prediction/#walkthrough) · [MP4](https://srthota11-byte.github.io/molecular-property-prediction/walkthrough.mp4)
- [Hosted full-suite CI](https://github.com/srthota11-byte/molecular-property-prediction/actions/runs/48254852440) · [Hosted container verification](https://github.com/srthota11-byte/molecular-property-prediction/actions/runs/48254858538) · [Pages deployment](https://github.com/srthota11-byte/molecular-property-prediction/actions/runs/48254437230)

## Archive and preserved artifacts

The downloadable ZIP is **1,642,359 bytes** with SHA-256 `d07574d4c2e6d89953f11d589506d6d843635787a22dfd2623d366759df8ce6c`. I fetched the final asset over unsigned HTTPS and verified its sidecar and all 11 archive entries. I verified the entries again after extraction for the native quickstart. The archive includes the four approved checkpoints, trusted manifest, approved public benchmark, compiled UI, run guide, and bundled dependency notices. The dependency and source installation commands are in [the run guide](release-run.md).

| Record | SHA-256 |
| --- | --- |
| Approved Phase 0 manifest | `963b2cabbc13b3c1d44c9ad39a7bca338070455d73912692a0b998c37b566072` |
| Phase 3 freeze | `fce52a2683cb1fde15d5ef03d0ba25665e3904701b13aa7937f14ddec6576685` |
| Phase 3 scored benchmark | `fe3206d82752312c73d54cc5548b18d446acccb6c5a030105e546daebfcb3545` |
| Phase 3 scoring event | `9b9839d0cb8eb67e1b1f6c5c2cf08d69b8c2ee196c91925e57306174d3d3c5ee` |
| Phase 3 prediction seal | `709eb7e4a4b2cfbc026bcd21db56d9cbfe01a74fc33d4274f64402588c04bc34` |
| Serving manifest | `ebd53f12c26561a6ccbf5eba1f319c047bfc51d9b85ebae0337b4c6f03cd6ab2` |
| Public benchmark JSON | `1f3ef8725ba0e74581a76c87cc4911049b55ed2b9d721e1973da254e8f510f6b` |
| MPNN dropout 0.0, seed 11 | `1f151741d0fd606a8a87032cc545d08faaf9a40b2105400988a27220a307af72` |
| XGBoost depth 6, seed 11 | `261b92245bb7d465cf5182db574bcffb568f1160a3c1072b341073a4e907e686` |
| Ridge alpha 10 | `288c6beb8fa9d7db248a0513a946f216deecb4105117065a33245e58903c2a38` |
| Train median | `78acbe876f522d6b42f1c4474fe1f16779551c247e99f9c64b096081a09b12a2` |
| Public walkthrough MP4 | `757612621abeaf3b78701f1933334f4b03ac66ed714bf979ba31a5f77460e65f` |

The preservation check revalidated the Phase 3 freeze against its original code, configuration, checkpoints and timing evidence. The primary and staged Phase 0 manifest and train/validation hashes matched the approved split. The Git index audit examined the exact staged blobs. Private data, individual outputs, private run records, credentials, local paths, environments, and caches stayed outside the public source, archive, and Pages build. The walkthrough and preview show demonstration inputs. The release checks left training and held-out scoring closed.

## Verification results

| Check | Evidence |
| --- | --- |
| Clean Windows native install | Windows 11 x86-64, CPython 3.12.10, fresh isolated environment from source commit `8333391`, CPU Torch 2.7.1+cpu, and a separately verified extraction. The final source changes after this native check were limited to Docker and CI. |
| Native production smoke | Default loopback port 8000 became ready. Real aspirin predictions were −1.7809013 MPNN and −2.0492547 XGBoost log₁₀(mol/L). Desktop and narrow Chrome verified zoom/pan/reset, a four-row batch with two errors, formula-safe CSV with zero repeat requests, and the benchmark. Three consecutive 500-row four-model requests took 1.575, 1.496, and 1.507 seconds. |
| Hosted full suite | Ubuntu 24.04 amd64, CPU Torch 2.7.1+cpu. All **54 Python tests** passed with zero skips. The pinned npm install, type-check/build, and desktop/narrow production browser smoke using synthetic predictions passed. The strict pytest flag was also checked against an environment missing graph and serving dependencies, where both collection skips failed the run as intended. |
| Clean Linux Docker run | Ubuntu 24.04 GitHub-hosted runner, Linux amd64 image from the final source tag. Docker used a read-only mount of the separately extracted bundle and a loopback-only host port, with 2 CPUs and 1 GiB RAM. The container checked CPU-only Torch and absence of a dataset. Cold start to the first successful readiness probe was **4.815 s**. |
| Docker browser and load | Chrome/Chromium 159.0.8154.6 passed production single, mixed CSV, export, and benchmark in both viewports. The container completed three 500-row, four-model requests in **0.610 / 0.589 / 0.589 s**, with 6,000 finite outputs. Cgroup memory peaked at **456,613,888 bytes (435.46 MiB)**. Docker reported `oom=false running=true` after the load test. |
| Static subpath and deployed playback | Tested locally at `/molecular-property-prediction/` before deployment. Fresh signed-out desktop and narrow Chrome contexts verified the deployed benchmark data hash and made zero prediction API calls. The 35.4-second 1280 × 920 H.264 recording played in both viewports, and FFmpeg decoded it in full from the public URL. |

The initial hosted candidate built but failed at startup because Debian slim lacked `libXrender.so.1`, required by RDKit drawing. The corrected image installs the drawing libraries and validates depiction during image build. The successful second candidate used the same archive bytes. The final release tag and signed-out asset hash were independently checked after promotion.

XGBoost leads the held-out mean MAE at **0.764002**, and MPNN dropout 0.0, seed 11 remains the validation-selected serving default. The dashboard distinguishes those two decisions. The paired MPNN − XGBoost difference is **+0.003742 log10 units** with a 95% component-bootstrap interval **[−0.029676, +0.038130]**.

## Scope and hosting decision

The project uses the owner-approved public repository and retains copyright on project code and checkpoints. There is no open license grant for either. Dataset attribution and dependency terms are separate. The README cites the original CC0 Dataverse deposit and the TDC CC BY 4.0 distribution, and describes the preprocessing and scaffold-aware split. GitHub Pages and standard public-repository Actions runners keep the release within the $0 budget. [GitHub Pages availability](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site) · [GitHub Actions billing](https://docs.github.com/en/actions/concepts/billing-and-usage)

The time-boxed hosting check found that Hugging Face requires a paid plan to create a new Docker Space. Render lists its free web tier at 0.1 CPU and 512 MB. The earlier WSL process used about 451 MiB on a 500-row request, leaving limited headroom at that free tier before container overhead. This release uses the recording for the public inference walkthrough. Provider-limit inference and live inference remain unverified. [Hugging Face Spaces](https://huggingface.co/docs/hub/en/spaces-overview) · [Render compute plans](https://render.com/docs/compute-plans)

## Resume bullets

- Built an RDKit-based AqSolDB ingestion, canonicalization, and scaffold-aware splitting pipeline that retained **8,742 molecules**, then shipped a local CPU prediction app with 2D structure inspection and CSV batch export.
- Benchmarked XGBoost and a custom edge-conditioned MPNN on the same 1,748 held-out molecules, measuring mean MAE of **0.764002** and **0.767744** log10 units, respectively. XGBoost had the lower held-out mean MAE.
- Measured **1,502.8 molecules/sec** for the local MPNN SMILES-to-prediction pipeline on an **RTX 3060 at batch 128**, including parsing, representation, batching, and device transfer.

## Changed files

| File | Purpose |
| --- | --- |
| `Dockerfile`, `.dockerignore`, `src/molprop/app.py` | Digest-pinned multistage CPU image, minimal context, system drawing libraries, and explicit bind host with native loopback default |
| `.github/workflows/fixtures.yml`, `tests/conftest.py`, `scripts/serve_browser_fixture.py` | Full CPU offline CI, failure on skipped suites, and browser smoke with synthetic inputs |
| `.github/workflows/release-check.yml`, `scripts/smoke_cpu_load.py` | Hosted clean-checkout container, actual release-asset validation, and repeated prediction measurements |
| `.github/workflows/pages.yml`, `frontend/src/main.tsx`, `frontend/src/style.css`, `frontend/package.json`, `frontend/tsconfig.json` | Static subpath build that reuses the existing benchmark view |
| `frontend/tests/pages.mjs`, `frontend/tests/production.mjs`, `frontend/tests/record.mjs` | Signed-out Pages playback, production browser checks, and demonstration recording |
| `docs/public/`, `frontend/public/third-party-notices.txt` | Exact public benchmark, demo media and captions, and bundled frontend dependency notices |
| `scripts/release_cpu.py`, `scripts/audit_public_index.py`, `.gitattributes`, `.gitignore` | Allowlisted archive, exact Git index audit, byte-preserving benchmark settings, and ignored local artifacts |
| `README.md`, `docs/release-run.md`, `docs/phase-5-report.md` | Portfolio overview, launch and reproduction guide, and release verification report |

## Commands executed

Build from the locked frontend tree and create the audited archive:

```powershell
npm --prefix frontend ci --no-audit --no-fund
npm --prefix frontend run build
if ($LASTEXITCODE) { exit $LASTEXITCODE }
.\.venv-app\Scripts\python.exe scripts/release_cpu.py build --bundle runs/phase4-production-final/serving --site frontend/dist --guide docs/release-run.md --output runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip
exit $LASTEXITCODE
```

Record using the local CPU app and convert the completed Chrome capture:

```powershell
.\.venv-app\Scripts\python.exe -m molprop.app --bundle runs/phase4-production-final/serving --frontend frontend/dist --port 8065
npm --prefix frontend exec -- playwright install ffmpeg
Push-Location frontend
node tests/record.mjs
Pop-Location
$clips = @(Get-ChildItem -LiteralPath runs/phase5-demo -Filter '*.webm' -File)
if ($clips.Count -ne 1) { throw 'Expected exactly one recorded Chrome clip' }
ffmpeg -hide_banner -loglevel warning -n -i $clips[0].FullName -an -c:v libx264 -preset fast -crf 26 -pix_fmt yuv420p -movflags +faststart docs/public/walkthrough.mp4
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Copy-Item -LiteralPath runs/phase5-demo/preview.png -Destination docs/public/preview.png
ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height -of json docs/public/walkthrough.mp4
```

Build and exercise the Pages subpath locally, then verify the public deployment:

```powershell
npm --prefix frontend run build:pages -- --base=/molecular-property-prediction/
if ($LASTEXITCODE) { exit $LASTEXITCODE }
.\.venv-app\Scripts\python.exe scripts/release_cpu.py pages --site frontend/dist-pages --benchmark docs/public/benchmark-public.json --video docs/public/walkthrough.mp4 --captions docs/public/walkthrough.vtt
if ($LASTEXITCODE) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Path runs/phase5-site | Out-Null
Copy-Item -LiteralPath frontend/dist-pages -Destination runs/phase5-site/molecular-property-prediction -Recurse
```


```powershell
.\.venv-app\Scripts\python.exe -m http.server 8070 --bind 127.0.0.1 --directory runs/phase5-site
# In a separate terminal
Push-Location frontend
node tests/pages.mjs
Pop-Location
$env:MOLPROP_PAGES_URL='https://srthota11-byte.github.io/molecular-property-prediction/'
$env:MOLPROP_EVIDENCE='../runs/phase5-public-pages-evidence'
Push-Location frontend
try { node tests/pages.mjs; exit $LASTEXITCODE } finally { Pop-Location }
ffmpeg -v error -xerror -i https://srthota11-byte.github.io/molecular-property-prediction/walkthrough.mp4 -f null -
```

Check the extracted release with a clean Windows source checkout:

```powershell
$ErrorActionPreference='Stop'
git clone --no-local . runs/phase5-clean-final
if ($LASTEXITCODE) { exit $LASTEXITCODE }
.\.venv-app\Scripts\python.exe scripts/release_cpu.py verify runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip --sha256 d07574d4c2e6d89953f11d589506d6d843635787a22dfd2623d366759df8ce6c --extract runs/phase5-extracted
if ($LASTEXITCODE) { exit $LASTEXITCODE }
py -3.12 -m venv runs/phase5-native-venv
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$p=Resolve-Path runs/phase5-native-venv/Scripts/python.exe
Push-Location runs/phase5-clean-final
try {
    & $p -m pip install --only-binary=:all: --no-deps -r requirements-graph-linux.txt
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $p -m pip install --only-binary=:all: -r requirements-app.txt
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $p -m pip install --no-build-isolation --no-deps .
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $p -m pip check
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $p -c 'import torch; assert torch.version.cuda is None; print(torch.__version__)'
    if (Test-Path data) { throw 'Unexpected dataset path in the fresh source clone' }
} finally { Pop-Location }
```


```powershell
Push-Location runs/phase5-clean-final
..\phase5-native-venv\Scripts\python.exe -m molprop.app --bundle ../phase5-extracted/serving --frontend ../phase5-extracted/site
# Smoke commands ran from the workspace root in a separate terminal.
```


```powershell
$env:MOLPROP_EVIDENCE='../runs/phase5-native-evidence'
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/ready
npm --prefix frontend run smoke
if ($LASTEXITCODE) { exit $LASTEXITCODE }
.\.venv-app\Scripts\python.exe scripts/smoke_cpu_load.py --url http://127.0.0.1:8000
```

Run the full strict test suite, stage reviewed source, and publish the candidate:

```powershell
.\.venv-app\Scripts\python.exe -m pytest -q --require-all
$ErrorActionPreference='Stop'
git init -b main
if ($LASTEXITCODE) { exit $LASTEXITCODE }
git config --local user.name srthota11-byte
git config --local user.email '233466874+srthota11-byte@users.noreply.github.com'
.\.venv-app\Scripts\python.exe scripts/audit_public_index.py --stage
if ($LASTEXITCODE) { exit $LASTEXITCODE }
git ls-files | Set-Content -Encoding utf8 runs/phase5-release-final/public-source-index.txt
git commit -m 'Release MolProp Studio CPU application and frozen benchmark'
exit $LASTEXITCODE
$ErrorActionPreference='Stop'
.\.venv-app\Scripts\python.exe scripts/audit_public_index.py --stage
if ($LASTEXITCODE) { exit $LASTEXITCODE }
.\.venv-app\Scripts\python.exe scripts/release_cpu.py verify runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip --sha256 d07574d4c2e6d89953f11d589506d6d843635787a22dfd2623d366759df8ce6c
if ($LASTEXITCODE) { exit $LASTEXITCODE }
git commit -m 'Verify release checksum from the documented CLI'
if ($LASTEXITCODE) { exit $LASTEXITCODE }
gh repo create srthota11-byte/molecular-property-prediction --public --description 'Local CPU aqueous-solubility app and frozen AqSolDB benchmark' --homepage 'https://srthota11-byte.github.io/molecular-property-prediction/' --source . --remote origin --push
exit $LASTEXITCODE
```


```powershell
$repo='srthota11-byte/molecular-property-prediction'
gh release create v0.1.0-rc.1 runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip.sha256 --repo $repo --target main --prerelease --title "MolProp Studio v0.1.0 release candidate" --notes "Verification candidate for the hosted Linux CPU container gate. The final release follows verification of this exact archive."
if ($LASTEXITCODE) { exit $LASTEXITCODE }
gh workflow run release-check.yml --repo $repo --ref main -f candidate_tag=v0.1.0-rc.1 -f archive_sha256=d07574d4c2e6d89953f11d589506d6d843635787a22dfd2623d366759df8ce6c
exit $LASTEXITCODE
```


```powershell
$repo='srthota11-byte/molecular-property-prediction'
gh api "repos/$repo/pages" --method POST -f build_type=workflow --jq '{html_url,build_type,status}'
if ($LASTEXITCODE) { exit $LASTEXITCODE }
gh workflow run pages.yml --repo $repo --ref main
exit $LASTEXITCODE
```

Correct the image and dispatch the second candidate:

```powershell
$ErrorActionPreference='Stop'
$repo='srthota11-byte/molecular-property-prediction'
.\.venv-app\Scripts\python.exe scripts/audit_public_index.py --stage
if ($LASTEXITCODE) { exit $LASTEXITCODE }
git commit -m 'Install RDKit drawing libraries in the CPU image'
if ($LASTEXITCODE) { exit $LASTEXITCODE }
git push origin main
if ($LASTEXITCODE) { exit $LASTEXITCODE }
gh release create v0.1.0-rc.2 runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip.sha256 --repo $repo --target main --prerelease --title "MolProp Studio v0.1.0 verification candidate 2" --notes "Second verification candidate with the same CPU archive and a corrected RDKit image runtime. The final release follows hosted verification."
if ($LASTEXITCODE) { exit $LASTEXITCODE }
gh workflow run release-check.yml --repo $repo --ref main -f candidate_tag=v0.1.0-rc.2 -f archive_sha256=d07574d4c2e6d89953f11d589506d6d843635787a22dfd2623d366759df8ce6c
exit $LASTEXITCODE
```

The hosted [container workflow](../.github/workflows/release-check.yml) ran these core build and invocation commands against the verified extract:
```sh
docker build --platform linux/amd64 --pull -t molprop-studio:verification .
docker run -d --name molprop-verification --cpus 2 --memory 1g --memory-swap 1g \
  --read-only --tmpfs /tmp:rw --env HOME=/tmp -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$RUNNER_TEMP/molprop-release/serving,dst=/serving,readonly" molprop-studio:verification
npm --prefix frontend run smoke
python scripts/smoke_cpu_load.py --url http://127.0.0.1:8000
docker exec molprop-verification cat /sys/fs/cgroup/memory.peak
```
Collect evidence, promote and verify publication:

```powershell
$repo='srthota11-byte/molecular-property-prediction'
gh run download 48254858538 --repo $repo --name verified-container-evidence --dir runs/phase5-container-evidence
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Get-Content -LiteralPath runs/phase5-container-evidence/cold-start.txt,runs/phase5-container-evidence/memory-peak-bytes.txt,runs/phase5-container-evidence/container-state.txt,runs/phase5-container-evidence/repeated-batch.json,runs/phase5-container-evidence/browser-smoke.json
```


```powershell
$ErrorActionPreference='Stop'
$repo='srthota11-byte/molecular-property-prediction'
foreach ($run in 48254858538,48254852440) {
    $outcome = gh run view $run --repo $repo --json conclusion --jq .conclusion
    if ($LASTEXITCODE -or $outcome -ne 'success') { throw "Release verification $run did not pass" }
}
gh release create v0.1.0 runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip runs/phase5-release-final/molprop-studio-cpu-v0.1.0.zip.sha256 --repo $repo --target 8690c9a8524422b3aaf8af697aba00d7fc35e1d0 --latest --title "MolProp Studio v0.1.0 · CPU release" --notes-file runs/phase5-release-final/release-notes.md
exit $LASTEXITCODE
```


```powershell
$ErrorActionPreference='Stop'
$repo='srthota11-byte/molecular-property-prediction'
$meta=gh release view v0.1.0 --repo $repo --json tagName,isDraft,isPrerelease,assets,url | ConvertFrom-Json
if ($meta.tagName -ne 'v0.1.0' -or $meta.isDraft -or $meta.isPrerelease) { throw 'Final release status differs' }
$tag=git ls-remote origin refs/tags/v0.1.0
if ($tag -notmatch '^8690c9a8524422b3aaf8af697aba00d7fc35e1d0') { throw 'Final tag differs from container-tested source' }
$path='runs/phase5-release-final'
$download="https://github.com/$repo/releases/download/v0.1.0"
curl.exe --fail --silent --show-error --location "$download/molprop-studio-cpu-v0.1.0.zip" --output "$path/downloaded.zip"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
curl.exe --fail --silent --show-error --location "$download/molprop-studio-cpu-v0.1.0.zip.sha256" --output "$path/downloaded.zip.sha256"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$expected='d07574d4c2e6d89953f11d589506d6d843635787a22dfd2623d366759df8ce6c'
if ((Get-Content "$path/downloaded.zip.sha256" -Raw).Trim() -ne "$expected  molprop-studio-cpu-v0.1.0.zip") { throw 'Published sidecar differs' }
.\.venv-app\Scripts\python.exe scripts/release_cpu.py verify "$path/downloaded.zip" --sha256 $expected
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$meta.url
$tag
```

Verify the preserved freeze without opening held-out files:

```powershell
@'
import hashlib
from pathlib import Path
from molprop.benchmark import verify_frozen
from molprop.benchmark_selection import protocol_inputs
from molprop.serving_bundle import APPROVED, verify_bundle

source = Path("runs/phase3-benchmark")
for name, expected in APPROVED.items():
    actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
    assert actual == expected
    print(name, actual)
_, freeze = protocol_inputs()
verify_frozen(source, APPROVED["frozen.json"], freeze)
for root in (Path("data/processed"), Path("data/dev-phase1")):
    assert hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest() == freeze["manifest_sha256"]
    for fold in ("train", "validation"):
        assert hashlib.sha256((root/f"{fold}.tsv").read_bytes()).hexdigest() == freeze["folds"][fold]["tsv_sha256"]
verify_bundle(Path("runs/phase5-extracted/serving"))
print("Frozen source, split pins, and extracted serving bundle matched.")
'@ | .\.venv\Scripts\python.exe -
```


Audit and publish the verification report:

```powershell
.\.venv-app\Scripts\python.exe scripts/audit_public_index.py --stage --with-report
git commit -m 'Document verified Phase 5 public release'
git push origin main
```

## Unverified checks and known issues

No local Docker engine was present. The actual Linux image build and container smoke ran on GitHub Actions. The recorded walkthrough provides the public demonstration. This phase did not verify macOS, ARM64 images, physical mobile hardware, Firefox, Safari, or a live hosted inference endpoint. GitHub annotated several action dependencies that target Node 20 and ran them on Node 24. Starlette also emitted its existing test-client HTTPX deprecation warning. Neither warning prevented the verified release.
