"""Restore archived LIBERO and LeWM publisher inputs from pinned sources."""

import argparse
import json
from pathlib import Path

from checkpoints import acquire, destination, matches
from libero_source import fetch, fetch_metadata, load_selection

ROOT = Path(__file__).resolve().parents[2]


def restore(root, cache=None, libero_data=None, libero_metadata=None, verify_only=False):
    spec = json.loads((root / "source_assets.json").read_text())
    catalog = json.loads((ROOT / "config/eval/protocols/study_source_assets.json").read_text())
    assets = catalog.get(spec["archive"])
    if assets is None or assets != spec["source_assets"]:
        raise ValueError("Archive source specification differs from the pinned catalog")
    selection = {row["path"]: row for row in load_selection()}
    seen = set()
    for asset in assets:
        target = destination(root, asset["path"])
        if target in seen or (target.exists() and not matches(target, asset["sha256"], asset["bytes"])):
            raise ValueError(f"Duplicate or mismatched destination: {target}")
        seen.add(target)
    for asset in assets:
        target = destination(root, asset["path"])
        if matches(target, asset["sha256"], asset["bytes"]):
            continue
        if verify_only:
            raise FileNotFoundError(target)
        kind = asset["kind"]
        if kind == "url" and cache is None:
            acquire(asset["url"], target, asset["sha256"], asset["bytes"])
            continue
        if kind == "url":
            source = cache / asset["sha256"]
        elif kind == "libero_member":
            if libero_data is None:
                fetch(root / ".libero-source", selection[asset["source_path"]])
                source = root / ".libero-source" / asset["source_path"]
            else:
                source = libero_data / asset["source_path"]
        elif kind == "libero_metadata":
            if libero_metadata is None:
                fetch_metadata(root / ".libero-metadata", asset["source_path"])
                source = root / ".libero-metadata" / asset["source_path"]
            else:
                source = libero_metadata / asset["source_path"]
        else:
            raise ValueError(f"Unsupported source kind: {kind}")
        if not matches(source, asset["sha256"], asset["bytes"]):
            raise ValueError(f"Source checksum differs: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    print(f"{len(assets)} publisher input files verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--libero-data", type=Path)
    parser.add_argument("--libero-metadata", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    restore(args.directory, args.cache, args.libero_data, args.libero_metadata, args.verify_only)
