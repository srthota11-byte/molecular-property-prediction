"""Build and verify the small public CPU release and the static benchmark assets."""

import argparse
import hashlib
import io
import json
import re
import stat
import zipfile
import zlib
from pathlib import Path


VERSION = "v0.1.0"
MANIFEST = "serving/serving-manifest.json"
PUBLIC = "serving/benchmark-public.json"
NOTICES = "site/third-party-notices.txt"
MANIFEST_SHA = "ebd53f12c26561a6ccbf5eba1f319c047bfc51d9b85ebae0337b4c6f03cd6ab2"
PUBLIC_SHA = "1f3ef8725ba0e74581a76c87cc4911049b55ed2b9d721e1973da254e8f510f6b"
MODELS = {
    "mpnn": "serving/models/mpnn.pt",
    "ridge_descriptors": "serving/models/ridge_descriptors.joblib",
    "train_median": "serving/models/train_median.joblib",
    "xgb_morgan_descriptors": "serving/models/xgb_morgan_descriptors.joblib",
}
PRIVATE = re.compile(rb"libxgboost|[a-z]:[\\/]+(?:Users|mnt)|/home/[a-z0-9_-]+/|mol-[a-f0-9]{64}|"
                     rb"held_out/test_labels|validation_predictions\.tsv|gh[pousr]_[A-Za-z0-9]{20,}", re.I)
FRONTEND_ASSET = re.compile(rb'["\']/assets/(index-[\w-]+\.(?:js|css))["\']')
LIMIT = 32 * 1024**2


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frontend_names(index):
    files = [name.decode("ascii") for name in FRONTEND_ASSET.findall(index)]
    require(len(files) == 2 and {Path(name).suffix for name in files} == {".js", ".css"},
            "Compiled index must reference exactly one hashed JS bundle and one CSS bundle")
    return [f"site/assets/{name}" for name in files]


def audit_files(files):
    expected = {MANIFEST, PUBLIC, NOTICES, *MODELS.values(), "RUN.md", "site/index.html",
                *frontend_names(files["site/index.html"])}
    require(files.keys() == expected, "The archive does not match the exact entry allowlist")
    require(sha(files[MANIFEST]) == MANIFEST_SHA, "Serving manifest checksum mismatch")
    require(sha(files[PUBLIC]) == PUBLIC_SHA, "Public benchmark checksum mismatch")
    manifest = json.loads(files[MANIFEST])
    for model, path in MODELS.items():
        spec = manifest["models"][model]
        require(spec["path"] == path.removeprefix("serving/"), f"Model path differs for {model}")
        require(sha(files[path]) == spec["sha256"], f"Checkpoint checksum mismatch for {model}")
        if path.endswith(".joblib"):
            require(not PRIVATE.search(zlib.decompress(files[path])), f"Private metadata in {model}")
        else:
            with zipfile.ZipFile(io.BytesIO(files[path])) as checkpoint:
                for entry in checkpoint.namelist():
                    if entry.endswith(".pkl"):
                        require(not PRIVATE.search(checkpoint.read(entry)), f"Private metadata in {model}")
    for path in expected - set(MODELS.values()):
        require(not PRIVATE.search(files[path]), f"Private content detected in {path}")


def verify(archive, expected_sha, extract=None):
    require(archive.stat().st_size <= LIMIT, "Archive is too large")
    blob = archive.read_bytes()
    require(sha(blob) == expected_sha.lower(), "Archive SHA-256 mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as zipped:
        entries = zipped.infolist()
        names = {entry.filename for entry in entries}
        require(len(names) == len(entries) == 11, "Unexpected or duplicate archive entries")
        require(sum(entry.file_size for entry in entries) <= LIMIT, "Uncompressed archive is too large")
        for entry in entries:
            path = Path(entry.filename)
            require(not path.is_absolute() and ".." not in path.parts and "\\" not in entry.filename
                    and ":" not in entry.filename and stat.S_IFMT(entry.external_attr >> 16) == stat.S_IFREG,
                    "Unsafe archive entry")
        files = {entry.filename: zipped.read(entry) for entry in entries}
    audit_files(files)
    if extract:
        extract.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            path = extract / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        audit_files({name: (extract / name).read_bytes() for name in files})
    return {"archive": archive.name, "sha256": sha(blob), "bytes": len(blob),
            "entries": {name: sha(data) for name, data in sorted(files.items())}}


def build(bundle, site, guide, output):
    index = (site / "index.html").read_bytes()
    files = {name: (bundle / name.removeprefix("serving/")).read_bytes()
             for name in (MANIFEST, PUBLIC, *MODELS.values())}
    files["site/index.html"] = index
    files[NOTICES] = (site / "third-party-notices.txt").read_bytes()
    files["RUN.md"] = guide.read_bytes()
    for name in frontend_names(index):
        files[name] = (site / name.removeprefix("site/")).read_bytes()
    audit_files(files)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, mode="x", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            zipped.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    checksum = sha(output.read_bytes())
    result = verify(output, checksum)
    output.with_suffix(output.suffix + ".sha256").write_text(f"{checksum}  {output.name}\n", encoding="ascii")
    return result


def pages(site, benchmark, video, captions):
    data = benchmark.read_bytes()
    require(sha(data) == PUBLIC_SHA and not PRIVATE.search(data), "Public benchmark checksum mismatch")
    require((site / "index.html").is_file(), "Build the Pages entry point before staging")
    (site / "benchmark-public.json").write_bytes(data)
    (site / "walkthrough.mp4").write_bytes(video.read_bytes())
    (site / "walkthrough.vtt").write_bytes(captions.read_bytes())
    (site / ".nojekyll").write_bytes(b"")
    return {"public_benchmark_sha256": sha(data), "walkthrough_sha256": sha(video.read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("build")
    for arg in ("bundle", "site", "guide", "output"):
        pack.add_argument(f"--{arg}", required=True, type=Path)
    check = actions.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("--sha256", dest="expected_sha", required=True)
    check.add_argument("--extract", type=Path)
    static = actions.add_parser("pages")
    for arg in ("site", "benchmark", "video", "captions"):
        static.add_argument(f"--{arg}", required=True, type=Path)
    command = {"build": build, "verify": verify, "pages": pages}
    args = vars(parser.parse_args())
    action = args.pop("action")
    print(json.dumps(command[action](**args), indent=2))


if __name__ == "__main__":
    main()
