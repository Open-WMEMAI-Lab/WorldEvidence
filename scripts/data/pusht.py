"""Retrieve the pinned LeRobot PushT dataset files used by PLA05D–F."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

from checkpoints import acquire, destination

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "runs/reproduction/experiments/pla05d/data")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    dataset = next(item for item in json.loads((ROOT / "data/manifest.json").read_text())["datasets"]
                   if item["name"] == "LeRobot PushT")
    args.output.mkdir(parents=True, exist_ok=True)
    for entry in dataset["files"]:
        target = destination(args.output, entry["destination"])
        url = f"{dataset['source']}/resolve/{dataset['revision']}/{quote(entry['path'], safe='/')}"
        acquire(url, target, entry["sha256"], entry["bytes"], args.verify_only)
        print(f"{target.name}: verified")
    record = dataset["revision_record"].encode()
    if hashlib.sha256(record).hexdigest() != dataset["revision_record_sha256"]:
        raise ValueError("Dataset revision record checksum differs")
    path = args.output / "dataset_revision.json"
    if path.exists() and path.read_bytes() != record:
        raise ValueError(f"Dataset revision record differs: {path}")
    if not path.exists():
        if args.verify_only:
            raise FileNotFoundError(path)
        path.write_bytes(record)

if __name__ == "__main__":
    main()
