"""Download and verify the released AdaJEPA PushObj assets."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


def verify(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        raise ValueError(f"File size mismatch: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")


def prepare(output, archives, dataset):
    archives.mkdir(parents=True, exist_ok=True)
    for item in dataset["archives"]:
        archive = archives / item["file"]
        if not archive.exists():
            with tempfile.TemporaryDirectory(dir=archives) as folder:
                temp = Path(folder) / item["file"]
                subprocess.run(
                    ["curl", "--fail", "--location", "--retry", "3",
                     "--max-time", "600", item["download"], "-o", str(temp)],
                    check=True,
                )
                verify(temp, item)
                temp.rename(archive)
        verify(archive, item)
        with zipfile.ZipFile(archive) as source:
            for member in item["members"]:
                target = output / member["output"]
                if target.exists():
                    verify(target, member)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
                        temp = Path(folder) / target.name
                        with source.open(member["path"]) as src, temp.open("wb") as dst:
                            shutil.copyfileobj(src, dst, 1024 * 1024)
                        verify(temp, member)
                        temp.rename(target)
                print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[2] / "data/manifest.json"
    datasets = json.loads(manifest.read_text(encoding="utf-8"))["datasets"]
    dataset = next(d for d in datasets if d["name"] == "AdaJEPA PushObj")
    prepare(args.output.resolve(), (args.archives or args.output / "archives").resolve(), dataset)


if __name__ == "__main__":
    main()
