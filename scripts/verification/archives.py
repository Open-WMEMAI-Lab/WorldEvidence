#!/usr/bin/env python3
"""Verify locally acquired research archives against the consolidated inventory."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(inventory, directory):
    files = {}
    for path in directory.rglob("*"):
        if path.is_file():
            files.setdefault(path.name, []).append(path)
    report = []
    for item in inventory["archives"]:
        versions = [item, *item.get("variants", [])]
        candidates = sorted({p for version in versions for name in version["names"] for p in files.get(name, [])})
        expected = {version["sha256"]: version.get("bytes") for version in versions if version.get("sha256")}
        matched = []
        if not candidates:
            state = "missing"
        elif not expected:
            state = "unverified_no_checksum"
        else:
            for path in candidates:
                digest = sha256(path)
                if digest in expected and (expected[digest] is None or path.stat().st_size == expected[digest]):
                    matched.append(digest)
            state = "verified" if matched else "checksum_or_size_mismatch"
        row = {"names": item["names"], "status": state, "candidate_count": len(candidates)}
        if item.get("variants"):
            row["matched_sha256"] = sorted(set(matched))
        report.append(row)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    script = Path(__file__).resolve()
    release = script.parents[2] / "data/archive_inventory.json"
    historical = script.parents[1] / "dataset/archive_inventory.json"
    parser.add_argument("--inventory", type=Path,
                        default=release if release.is_file() else historical)
    parser.add_argument("--allow-partial", action="store_true",
                        help="Report missing groups without failing; checksum mismatches still fail.")
    args = parser.parse_args()
    if not args.archive_dir.is_dir():
        parser.error("archive_dir must be a directory")
    inventory = json.loads(args.inventory.read_text())
    report = verify(inventory, args.archive_dir)
    counts = {}
    for item in report:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    print(json.dumps({"counts": counts, "groups": report}, indent=2))
    if counts.get("checksum_or_size_mismatch", 0):
        return 1
    if not args.allow_partial and counts.get("verified", 0) != len(report):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
