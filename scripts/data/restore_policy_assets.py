"""Restore publisher-owned input files for PLA05D–F from pinned sources."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

from checkpoints import acquire, destination, matches

ROOT = Path(__file__).resolve().parents[2]


def restore(root, cache=None, verify_only=False):
    catalog = json.loads((ROOT / "data/manifest.json").read_text())
    pinned = {}
    for source in catalog["datasets"] + catalog["checkpoints"]:
        for record in source.get("files", []):
            url = f"{source['source']}/resolve/{source['revision']}/{quote(record['path'], safe='/')}"
            pinned[(url, record["sha256"])] = record.get("bytes")
    assets = json.loads((root / "source_assets.json").read_text())["source_assets"]
    seen = set()
    for asset in assets:
        target = destination(root, asset["path"])
        key = (asset["url"], asset["sha256"])
        if key not in pinned or pinned[key] != asset["bytes"] or target in seen:
            raise ValueError(f"Unregistered or duplicate publisher asset: {asset['path']}")
        seen.add(target)
        if target.exists() and not matches(target, asset["sha256"], asset["bytes"]):
            raise ValueError(f"Existing file differs: {target}")
    for asset in assets:
        target = destination(root, asset["path"])
        if cache and not verify_only:
            cached = cache / asset["sha256"]
            if not matches(cached, asset["sha256"], asset["bytes"]):
                raise ValueError(f"Invalid cached publisher file: {asset['path']}")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(cached.read_bytes())
        acquire(asset["url"], target, asset["sha256"], asset["bytes"], verify_only)
    print(f"{len(assets)} publisher input files verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Directory of SHA-256-named publisher files")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    restore(args.directory, args.cache, args.verify_only)
