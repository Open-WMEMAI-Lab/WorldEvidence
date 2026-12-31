"""Prepare the pinned GOLeWM Cube evaluation inputs from their publishers."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

from checkpoints import ROOT, acquire, destination, digest

SCORER_SHA256 = "92dc5cf019491f59596c3a0b59d918f04ad2290e124eab11d669537ac20d6ff5"
REGISTRY_SHA256 = "b792578d94098c3f03e64493cff064c89eeab0c2905a67ea068eb58e04d6bb2f"
SELECTION_SHA256 = "1cf7cd48d965388ea54ba0e06b8ab9a43e2a12b8ad1bbccc8b67215fc526b5ff"
CUBE_PREFIX = "checkpoints/GOLeWM-ogb-4slots-s3072/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.output
    document = json.loads((ROOT / "data/manifest.json").read_text())
    models = {row["name"]: row for row in document["checkpoints"]}
    datasets = {row["name"]: row for row in document["datasets"]}
    model = models["GOLeWM"]
    context = datasets["ContextWorld"]
    preplay = models["PreplayWM Reacher"]

    def fetch(source, revision, row, target):
        url = f"{source}/resolve/{revision}/{quote(row['path'], safe='/')}"
        acquire(url, target, row["sha256"], row["bytes"], args.verify_only)
        print(f"{target}: verified")

    cube = [row for row in model["files"] if row["path"].startswith(CUBE_PREFIX)]
    if {Path(row["path"]).name for row in cube} != {"config.json", "config.yaml", "weights_epoch_10.pt"}:
        raise ValueError("Incomplete Cube checkpoint records")
    for row in cube:
        fetch(model["source"], model["revision"], row,
              destination(root / "checkpoint", Path(row["path"]).name))

    selection = ROOT / "experiments/pla/pla05r/checkpoints/golewm/cw_selected_manifest.json"
    if digest(selection) != SELECTION_SHA256:
        raise ValueError("Cube data selection checksum mismatch")
    target = root / selection.name
    if args.verify_only:
        if not target.is_file() or digest(target) != SELECTION_SHA256:
            raise ValueError("Missing or different Cube data selection")
    elif target.exists():
        if not target.is_file() or digest(target) != SELECTION_SHA256:
            raise ValueError("Existing Cube data selection differs")
    else:
        root.mkdir(parents=True, exist_ok=True)
        target.write_bytes(selection.read_bytes())
    rows = json.loads(selection.read_text())
    for row in rows:
        fetch(context["source"], context["revision"], row,
              destination(root / "data", row["path"]))

    source = context["upstream_code"].replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/tree/", "/")
    acquire(f"{source}/contextworld/resources/task_registry.json", root / "cw_registry.json",
            REGISTRY_SHA256, 210829, args.verify_only)
    print(f"{root / 'cw_registry.json'}: verified")
    acquire(f"{source}/contextworld/benchmarks/paired_latent_response.py",
            root / "publisher_paired_scorer.py", SCORER_SHA256, 13265, args.verify_only)
    print(f"{root / 'publisher_paired_scorer.py'}: verified")
    scaler = next(row for row in preplay["files"] if row["path"] == "action_scalers_and_stats.json")
    fetch(preplay["source"], preplay["revision"], scaler, root / "preplay_action_scalers.json")


if __name__ == "__main__":
    main()
