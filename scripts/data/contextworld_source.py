#!/usr/bin/env python3
"""Download and verify the ContextWorld source used by the PLA experiments."""

import argparse
import hashlib
from pathlib import Path
import stat
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REVISION = "7eb848164657b0e643c4e6f452eda2e04f08ed39"
PREFIX = f"ContextWorld-{REVISION}/"
URL = f"https://codeload.github.com/Anguo-star/ContextWorld/zip/{REVISION}"
TREE_SHA256 = "c1897710db52bf57dec5fc5a32bb9b4db2947f089aa90d2f7da492d73184d76a"
MANIFEST_SHA256 = "8f59b8f076318f8dd9bbaab2270a59a5387a0247371e81174565f3f1b6d0297c"
FILE_COUNT = 125
SOURCE_BYTES = 5_688_607


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_source(archive):
    files, names = {}, set()
    total = 0
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            if not info.filename.startswith(PREFIX):
                raise ValueError(f"Unexpected archive path: {info.filename}")
            relative = info.filename[len(PREFIX):].removesuffix("/")
            parts = relative.split("/") if relative else []
            if (not parts and not info.is_dir()) or any(
                p in ("", ".", "..") or any(c in p for c in "\\:\r\n") for p in parts
            ):
                raise ValueError(f"Invalid archive path: {info.filename}")
            if relative in names:
                raise ValueError(f"Duplicate archive path: {relative}")
            names.add(relative)
            mode = stat.S_IFMT(info.external_attr >> 16)
            if mode not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
                raise ValueError(f"Unexpected archive member type: {relative}")
            if info.is_dir():
                continue
            total += info.file_size
            if total > SOURCE_BYTES or len(files) >= FILE_COUNT:
                raise ValueError("Unexpected source archive size")
            files[relative] = source.read(info)
    rows = [f"{sha256(data)}  {len(data)}  {name}\n" for name, data in files.items()]
    if (len(files) != FILE_COUNT or total != SOURCE_BYTES
            or sha256("".join(sorted(rows)).encode()) != TREE_SHA256):
        raise ValueError("ContextWorld source tree SHA-256 mismatch")
    if sha256(files["contextworld/resources/manifest.jsonl"]) != MANIFEST_SHA256:
        raise ValueError("ContextWorld source manifest SHA-256 mismatch")
    return files


def restore(files, output):
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError(f"Invalid output directory: {output}")
    for relative, data in files.items():
        parts = relative.split("/")
        target = output.joinpath(*parts)
        for depth in range(1, len(parts)):
            parent = output.joinpath(*parts[:depth])
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise ValueError(f"Invalid output directory: {parent}")
        if target.is_symlink() or (target.exists() and (
                not target.is_file() or target.read_bytes() != data)):
            raise ValueError(f"Existing source file differs: {target}")
    for relative, data in files.items():
        target = output.joinpath(*relative.split("/"))
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as file:
                file.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/reproduction/experiments/pla05i/upstream")
    parser.add_argument("--archive", type=Path,
                        help="Use a previously downloaded publisher ZIP")
    args = parser.parse_args()
    if args.archive:
        files = read_source(args.archive)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "contextworld.zip"
            subprocess.run(["curl", "--http1.1", "-fsSL", "--retry", "3",
                            "--retry-all-errors", "--connect-timeout", "15",
                            "--max-time", "180", "--max-filesize", "8388608",
                            "-o", str(archive), URL], check=True)
            files = read_source(archive)
    restore(files, args.output)
    print(f"ContextWorld: {len(files)} source files and manifest verified.")


if __name__ == "__main__":
    main()
