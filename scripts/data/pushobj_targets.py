"""Regenerate the published PushObj evaluation selection from pinned source files."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

CONFIG_SHA256 = "f78036e5186f236c37000f52e4532183807bd275ad5e4db1f8a2df7890e90fdd"


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def write_exact(path, content):
    if path.exists() and path.read_bytes() != content:
        raise FileExistsError(f"Choose a fresh output path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def restore(assets, selection, output, config_paths=()):
    spec = json.loads(selection.read_text())
    source = {}
    for shape, record in spec["source_files"].items():
        raw = checked_bytes(assets / record["path"], record["sha256"])
        # Only deserialize the exact publisher file verified above.
        source[shape] = pickle.loads(raw)["segments"]
    rows = []
    for record in spec["selection"]:
        segment = source[record["shape"]][record["segment_index"]]
        if (segment["ep_idx"], segment["offset"], segment["shape"]) != (
            record["episode"], record["offset"], record["shape"]
        ):
            raise ValueError("Publisher segment does not match recorded selection")
        rows.append({
            **record,
            "states": segment["states"].tolist(),
            "actions_pixel_units": segment["actions"].tolist(),
        })
    data = (json.dumps(rows, indent=1) + "\n").encode()
    if len(data) != spec["target_bytes"] or hashlib.sha256(data).hexdigest() != spec["target_sha256"]:
        raise ValueError("Regenerated selection differs from the published input")
    config = None
    if config_paths:
        config = checked_bytes(
            assets / "checkpoints/pushobj_shape_shift/hydra.yaml", CONFIG_SHA256
        )
    write_exact(output, data)
    for path in config_paths:
        write_exact(path, config)
    return len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--selection", type=Path, default=Path(__file__).resolve().parents[2] / "config/eval/protocols/pushobj_targets.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--training-config", type=Path, action="append", default=[])
    args = p.parse_args()
    print(f"Restored {restore(args.assets, args.selection, args.output, args.training_config)} exact publisher segments.")


if __name__ == "__main__":
    main()
