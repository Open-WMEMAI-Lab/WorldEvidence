#!/usr/bin/env python3
"""Download the pinned LIBERO-CF64k subset used in PLA05G."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/pla/pla05g"
REVISION = "c1f915a37d868dbb008d13b5621a38ec8c2eb373"
BASE = f"https://huggingface.co/datasets/OpenWAM-Stanford/LIBERO-CF64k/resolve/{REVISION}"
DEFAULT_OUTPUT = ROOT / "runs/reproduction/experiments/pla05g/data"
METADATA = {
    "dataset.json": (3124, "feb66f6b8d42bc174b82ce8d81ba114a21d3ebfc17ba5bf81d7c31bb6bebc085"),
    "dataset.py": (9723, "a8a2343c445d732ee2e952070e7bca48721f41c561a5f8fcd8656a935cde0aed"),
    "contexts.jsonl": (2329952, "c6cac22849cb97db2fc40d910c7ef3e6f7a5658b5e3a3c3a24976eb1b90e3c2f"),
    "samples.jsonl": (16462116, "daf1743ad4c4ce417c38a7c899e321807437b5bbadc884a42bdc905b66f6994b"),
    "shards.json": (25318, "a8c565dc97bd56c63401507e881dc9d2ad89c1edc54910fd45a7f6d7bdb2da29"),
    "LICENSE": (18656, "9e5f1b3c610b9c2da5c313bf81d577a7d1acec686bdb0384edefa6df0f90cd94"),
    "NOTICE": (2122, "d93e61a95a09e265f8a9ed80073e08db18afdd236dd1c6ac1627f061f6dad2a8"),
    "LICENSE.code": (34523, "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"),
    "LICENSE.upstream": (11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_selection():
    selection = json.loads((STUDY / "selection.json").read_text())
    ranges = json.loads((ROOT / "config/eval/libero_ranges.json").read_text())
    if ranges.get("schema_version") != 1 or ranges.get("dataset_revision") != REVISION:
        raise ValueError("Unexpected LIBERO range manifest revision.")
    offsets = ranges["ranges"]
    rows = [row for group in selection for row in (group["context"], *group["samples"])]
    paths = {row["path"] for row in rows}
    if len(selection) != 30 or len(rows) != 120 or len(paths) != 120 or paths != set(offsets):
        raise ValueError("LIBERO selection and range manifest differ.")
    for row in rows:
        path = row["path"]
        shard = row["shard"]
        start, end = offsets[path]
        count = row["bytes"]
        pattern = r"(contexts|samples)/[0-9]+\.npz"
        if (not re.fullmatch(pattern, path)
                or not re.fullmatch(r"shards/(contexts|samples)-[0-9]+\.tar", shard)
                or shard.split("/")[1].split("-")[0] != path.split("/")[0]
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or not isinstance(count, int) or count <= 0
                or not isinstance(start, int) or not isinstance(end, int)
                or start < 0 or start % 512 or end - start + 1 != count + 512):
            raise ValueError(f"Invalid LIBERO range: {path}")
        row["range"] = (start, end)
    return rows


def target_path(root, member):
    target = root / member
    if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe output path: {target}")
    return target


def validate_payload(data, row):
    if len(data) != row["bytes"] or digest(data) != row["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch: {row['path']}")


def decode_member(raw, row):
    if len(raw) != 512 + row["bytes"]:
        raise ValueError(f"Unexpected byte-range length: {row['path']}")
    header = tarfile.TarInfo.frombuf(raw[:512], "utf-8", "strict")
    if header.name != row["path"] or header.size != row["bytes"] or not header.isfile():
        raise ValueError(f"Unexpected TAR member: {row['path']}")
    data = raw[512:]
    validate_payload(data, row)
    return data


def download(url, count, byte_range=None):
    command = [
        "curl", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
        "--connect-timeout", "20", "--max-time", "300", "--max-filesize",
        str(count), "--write-out", "\n%{http_code}",
    ]
    if byte_range is not None:
        command += ["--range", f"{byte_range[0]}-{byte_range[1]}"]
    proc = subprocess.run(command + [url], capture_output=True, check=True)
    expected_status = b"\n206" if byte_range is not None else b"\n200"
    if proc.stdout[-4:] != expected_status:
        raise ValueError("Publisher returned an unexpected HTTP response.")
    return proc.stdout[:-4]


def install(target, loader, validator, verify_only):
    if target.exists():
        if not target.is_file():
            raise ValueError(f"Expected a regular file: {target}")
        validator(target.read_bytes())
        return "verified"
    if verify_only:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temp_path = None
        try:
            data = loader()
            validator(data)
            # Publish only fully checked bytes.
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".libero-",
                                             delete=False) as temp:
                temp_path = Path(temp.name)
                temp.write(data)
            os.replace(temp_path, target)
            return "downloaded"
        except (OSError, ValueError, tarfile.HeaderError, subprocess.CalledProcessError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
    raise RuntimeError("Unreachable")


def fetch(root, row, verify_only=False):
    target = target_path(root, row["path"])
    start, end = row["range"]
    # Distinct member queries preserve separate cached ranges for a shard.
    url = f"{BASE}/{quote(row['shard'], safe='/')}?download=true&member={quote(target.name)}"
    return install(target,
                   lambda: decode_member(download(url, end - start + 1, (start, end)), row),
                   lambda data: validate_payload(data, row),
                   verify_only)


def fetch_metadata(root, name, verify_only=False):
    count, sha = METADATA[name]
    target = target_path(root, name)

    def verify(data):
        if len(data) != count or digest(data) != sha:
            raise ValueError(f"Size or SHA-256 mismatch: {name}")

    return install(target, lambda: download(f"{BASE}/{quote(name)}", count), verify, verify_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--metadata-output", type=Path, help="Download pinned dataset metadata for the source audit.")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--path", action="append", help="Check/download a selected member (repeatable).")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        parser.error("--workers must be between 1 and 16")
    if not args.verify_only and shutil.which("curl") is None:
        parser.error("curl is required to download the dataset")
    rows = load_selection()
    if args.path:
        requested = set(args.path)
        rows = [row for row in rows if row["path"] in requested]
        if requested != {row["path"] for row in rows}:
            parser.error("--path must identify members of the committed selection")
    errors = []
    if args.metadata_output is not None:
        for name in METADATA:
            try:
                print(f"{name}: {fetch_metadata(args.metadata_output, name, args.verify_only)}", flush=True)
            except Exception as exc:
                errors.append(name)
                print(f"{name}: {exc}", flush=True)
    member_errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch, args.output, row, args.verify_only): row["path"] for row in rows}
        for job in concurrent.futures.as_completed(jobs):
            path = jobs[job]
            try:
                print(f"{path}: {job.result()}", flush=True)
            except Exception as exc:
                member_errors.append(path)
                print(f"{path}: {exc}", flush=True)
    print(f"{len(rows) - len(member_errors)}/{len(rows)} LIBERO-CF64k members verified.")
    if errors or member_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
