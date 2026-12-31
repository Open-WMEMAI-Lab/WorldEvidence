"""Download and verify the publisher's TriFinger datasets used in V9–V12."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def download(url, path, algorithm, expected):
    if path.is_file():
        if digest(path, algorithm) != expected:
            raise ValueError(f"Checksum mismatch: {path}")
        return
    temporary = path.with_name(path.name + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, 4 * 1024 * 1024)
            if digest(temporary, algorithm) != expected:
                raise ValueError(f"Checksum mismatch: {url}")
            os.replace(temporary, path)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
        finally:
            temporary.unlink(missing_ok=True)


def acquire(variant, root, manifest_only=False, verify_only=False):
    import yaml
    folder = variant["id"].removeprefix("trifinger-cube-").removesuffix("-v0").replace("-real-", "-")
    directory = root / folder
    if not verify_only:
        directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "dataset.yaml"
    url = variant["manifest_url"]
    if verify_only:
        if digest(manifest) != variant["manifest_sha256"]:
            raise ValueError(f"Manifest checksum mismatch: {manifest}")
    else:
        download(url, manifest, "sha256", variant["manifest_sha256"])
    metadata = yaml.safe_load(manifest.read_text())
    parts = metadata["md5_hash_parts"]
    if metadata["md5_hash_complete"] != variant["data_md5"] or len(parts) != metadata["n_parts"] or not parts:
        raise ValueError(f"Publisher manifest does not match the pinned dataset: {folder}")
    if manifest_only:
        return manifest

    target = directory / "data.mdb"
    expected = variant["data_sha256"]
    if target.exists() or verify_only:
        if target.stat().st_size != variant["bytes"] or digest(target) != expected:
            raise ValueError(f"Dataset checksum or size mismatch: {target}")
        return target

    temporary = directory / "data.mdb.tmp"
    sources = []
    try:
        for i, checksum in enumerate(parts):
            path = directory / f"part_{i:03d}"
            download(url.rsplit("/", 1)[0] + "/" + path.name, path, "md5", checksum)
            sources.append(path)
        with temporary.open("wb") as stream:
            for path in sources:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, stream, 4 * 1024 * 1024)
        if temporary.stat().st_size != variant["bytes"] or digest(temporary) != expected:
            raise ValueError(f"Reassembled dataset checksum or size mismatch: {folder}")
        os.replace(temporary, target)
        for path in sources:
            path.unlink()
    finally:
        temporary.unlink(missing_ok=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("V9", "V10", "V11", "V12", "all"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/reproduction/data/trifinger")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--manifest-only", action="store_true", help="Verify the pinned publisher manifests without downloading data.")
    group.add_argument("--verify-only", action="store_true", help="Verify previously downloaded datasets without network access.")
    args = parser.parse_args()
    datasets = json.loads((ROOT / "data/manifest.json").read_text())["datasets"]
    variants = next(row["variants"] for row in datasets if row["name"] == "TriFinger RL Datasets")
    for variant in variants:
        if args.study == "all" or variant["study"] == args.study:
            print(acquire(variant, args.output, args.manifest_only, args.verify_only))


if __name__ == "__main__":
    main()
