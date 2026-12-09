"""Stage only the portfolio publication allowlist and audit the exact Git index."""

import argparse
import hashlib
import re
import subprocess


FILES = tuple("""
.dockerignore
.gitattributes
.gitignore
.github/workflows/fixtures.yml
.github/workflows/pages.yml
.github/workflows/release-check.yml
Dockerfile
README.md
configs/aqsoldb-freeze.toml
configs/aqsoldb.toml
configs/baselines.toml
configs/benchmark-v1.toml
configs/mpnn-diagnostic.toml
configs/mpnn.toml
docs/aqsoldb.md
docs/benchmark-protocol-v1.md
docs/graphs.md
docs/public/benchmark-public.json
docs/public/preview.png
docs/public/walkthrough.mp4
docs/public/walkthrough.vtt
docs/release-run.md
frontend/index.html
frontend/package-lock.json
frontend/package.json
frontend/public/third-party-notices.txt
frontend/src/api.ts
frontend/src/export.ts
frontend/src/main.tsx
frontend/src/style.css
frontend/tests/pages.mjs
frontend/tests/production.mjs
frontend/tests/record.mjs
frontend/tsconfig.json
frontend/vite.config.ts
pyproject.toml
requirements-app.txt
requirements-baselines.txt
requirements-graph-linux.txt
requirements-graph-windows.txt
requirements-graph.txt
requirements.txt
scripts/audit_public_index.py
scripts/release_cpu.py
scripts/serve_browser_fixture.py
scripts/smoke_cpu_load.py
scripts/verify_app_validation.py
src/molprop/__init__.py
src/molprop/app.py
src/molprop/baselines.py
src/molprop/benchmark.py
src/molprop/benchmark_eval.py
src/molprop/benchmark_inference.py
src/molprop/benchmark_selection.py
src/molprop/data.py
src/molprop/development.py
src/molprop/features.py
src/molprop/graph_train.py
src/molprop/graphs.py
src/molprop/serving.py
src/molprop/serving_bundle.py
src/molprop/split.py
src/molprop/structures.py
tests/conftest.py
tests/test_baselines.py
tests/test_benchmark.py
tests/test_data.py
tests/test_graph.py
tests/test_serving.py
""".split())

PRIVATE_TEXT = re.compile(
    rb"[A-Za-z]:[\\/]+(?:Users|mnt)[\\/]|/home/[a-z0-9_-]+/|mol-[a-f0-9]{64}|[A-Z0-9]{20}@users\.noreply"
    rb"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}"
    rb"|AKIA[A-Z0-9]{16}|-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----", re.I,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--with-report", action="store_true")
    args = parser.parse_args()
    permitted = sorted((*FILES, "docs/phase-5-report.md") if args.with_report else FILES)
    if args.stage:
        subprocess.run(["git", "add", "--", *permitted], check=True)
    index = sorted(subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")[:-1])
    if permitted != index:
        raise ValueError(f"Index differs from reviewed set. Extra: {set(index) - set(permitted)}. "
                         f"Missing: {set(permitted) - set(index)}.")
    for name in index:
        data = subprocess.check_output(["git", "show", f":{name}"])
        if PRIVATE_TEXT.search(data):
            raise ValueError(f"Private path, molecule ID or credential pattern in {name}")
        if name == "docs/public/benchmark-public.json":
            actual = hashlib.sha256(data).hexdigest()
            expected = "1f3ef8725ba0e74581a76c87cc4911049b55ed2b9d721e1973da254e8f510f6b"
            if actual != expected:
                raise ValueError("Indexed public benchmark differs from the approved hash")
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    print(f"Audited the exact {len(index)}-file publication index.")


if __name__ == "__main__":
    main()
