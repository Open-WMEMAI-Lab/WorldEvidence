"""Check released measurement files against their recorded source digests."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    checked = {}
    root = root.resolve()

    def check(directory, name, expected):
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"Invalid measurement checksum: {name}")
        target = (directory / name).resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Result path outside the result directory: {name}")
        if digest(target) != expected:
            raise ValueError(f"Measurement differs from its source: {target}")
        if target in checked and checked[target] != expected:
            raise ValueError(f"Conflicting measurement records: {target}")
        checked[target] = expected

    groups = ("development", "pla", "benchmarks", "supporting", "evaluations")
    for group in groups:
        directory = root / group
        if not directory.is_dir():
            continue
        manifests = sorted({p for p in directory.rglob("*.json")
                            if p.name.lower() == "source.json" or p.name.lower().endswith("_source.json")})
        for path in manifests:
            document = json.loads(path.read_text())
            records = document if isinstance(document, list) else [document]
            for record in records:
                if not isinstance(record, dict):
                    continue
                members = record.get("files", record.get("members", {}))
                if isinstance(members, dict):
                    for name, metadata in members.items():
                        expected = metadata.get("sha256") if isinstance(metadata, dict) else metadata
                        if isinstance(expected, str) and len(expected) == 64:
                            check(path.parent, name, expected)
                # Explicit local names for source-scoped figure data.
                for metadata in record.get("sources", {}).values():
                    check(path.parent, metadata["file"], metadata["sha256"])

    # Numerical traces are stored with compact names; these aliases map
    # directly to the immutable source-member digests, not rendered videos.
    trajectories = root / "trajectories"
    for domain, fields in (
        ("pusht", {"frames.npz": "frame_sha256", "trace.json": "trace_sha256"}),
        ("tworoom", {"frames.npz": "npz_sha256", "trace.json": "metadata_sha256"}),
    ):
        directory = trajectories / domain
        if directory.is_dir():
            source = json.loads((directory / "source.json").read_text())
            for name, field in fields.items():
                check(directory, name, source[field])

    for domain, names in (
        ("cube", {"frames.npz": "wall_detour_replay_frames.npz",
                  "trace.npz": "00_detour_wall1.npz", "trace.json": "00_detour_wall1.json",
                  "replay.json": "replay_receipt.json"}),
        ("reacher", {"frames.npz": "14-source_damping.npz", "trace.json": "14-source_damping.json",
                     "replay.json": "PHYSICAL_REPLAY.json"}),
    ):
        directory = trajectories / domain
        if directory.is_dir():
            records = json.loads((directory / "source.json").read_text())["archive_members"]
            members = {record["file"]: record["sha256"] for record in records.values()}
            for name, member in names.items():
                check(directory, name, members[member])

    directory = trajectories / "comparison"
    if directory.is_dir():
        source = json.loads((directory / "source.json").read_text())
        for domain in ("pusht", "cube", "reacher", "tworoom"):
            check(directory, f"{domain}.npz", source[domain]["paired_rgb_npz_sha256"])
        check(directory, "tworoom_trace.json", source["tworoom"]["trace_sha256"])
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    checked = verify(args.results)
    if not checked:
        raise SystemExit("No numerical source records found.")
    print(f"Verified {len(checked)} source measurement files.")


if __name__ == "__main__":
    main()
