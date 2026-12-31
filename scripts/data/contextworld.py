#!/usr/bin/env python3
"""Restore the pinned ContextWorld evaluator and source manifest for PLA05I."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import zipfile

ARCHIVE_SHA256 = "f0ed2f69b4ac500a3d863159ebd94aee4c2460d5499cecee716e6ac1d326391b"
MANIFEST_SHA256 = "8f59b8f076318f8dd9bbaab2270a59a5387a0247371e81174565f3f1b6d0297c"
PREFIX = "WorldEvidence_PLA05IJK/pla05i/upstream/"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "experiments/pla05i/upstream"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    with args.archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise SystemExit("PLA05IJK archive SHA-256 mismatch")
    with zipfile.ZipFile(args.archive) as archive:
        files = {}
        for info in archive.infolist():
            if not info.filename.startswith(PREFIX) or info.is_dir():
                continue
            relative = PurePosixPath(info.filename.removeprefix(PREFIX))
            if relative.is_absolute() or ".." in relative.parts:
                raise SystemExit("Invalid upstream archive entry")
            files[relative] = archive.read(info)
        manifest = files[PurePosixPath("contextworld/resources/manifest.jsonl")]
        if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
            raise SystemExit("ContextWorld source manifest SHA-256 mismatch")
        for relative, data in files.items():
            target = args.output / relative
            if target.exists() and target.read_bytes() != data:
                raise SystemExit(f"Existing upstream file differs: {target}")
        for relative, data in files.items():
            target = args.output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(data)
    print(f"Restored {len(files)} upstream files; source manifest verified.")


if __name__ == "__main__":
    main()
