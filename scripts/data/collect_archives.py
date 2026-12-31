"""Collect the exact experiment archives from local research storage."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
import tarfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_names(item, source=None):
    names = list(item["names"])
    if source is not None and zipfile.is_zipfile(source):
        names.extend(name + ".zip" for name in item["names"] if not Path(name).suffix)
    for name in names:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid archive name: {name}")
    return list(dict.fromkeys(names))


def verify_container(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            corrupt = archive.testzip()
            if corrupt is not None:
                raise ValueError(f"Corrupt ZIP member: {corrupt}")
    elif tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as archive:
            for member in archive:
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        while stream.read(1024 * 1024):
                            pass
    else:
        raise ValueError(f"Unrecognized archive format: {path.name}")


def collect(inventory, sources, output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    expected = {}
    named = {}
    for item in inventory["archives"]:
        if not item.get("sha256"):
            raise ValueError(f"Missing archive identity: {item['names']}")
        for version in [item, *item.get("variants", [])]:
            if not version.get("sha256"):
                raise ValueError(f"Missing archive identity: {version['names']}")
            if version.get("bytes") is None:
                for name in archive_names(version):
                    named.setdefault(name, set()).add(version["sha256"])
            else:
                expected.setdefault(version["bytes"], set()).add(version["sha256"])

    # Use the recorded name when the archive size is unavailable.
    found = {}
    seen = set()
    for source in [output, *sources]:
        for path in sorted(source.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            size = path.stat().st_size
            candidates = expected.get(size, set()) | named.get(path.name, set())
            if not candidates:
                continue
            sha = digest(path)
            if sha in candidates:
                found.setdefault(sha, path)

    rows = []
    for item in inventory["archives"]:
        versions = [item, *item.get("variants", [])]
        matches = [version for version in versions if version["sha256"] in found]
        if not matches:
            rows.append({"names": item["names"], "sha256": item["sha256"], "status": "missing"})
            continue
        first_name = output / archive_names(item)[0]
        version = next((v for v in matches if found[v["sha256"]] == first_name), matches[0])
        sha = version["sha256"]
        source = found[sha]
        names = archive_names(item, source)
        verify_container(source)
        # Reject conflicts before writing any aliases.
        for name in names:
            target = output / name
            if target.is_symlink():
                raise FileExistsError(f"Symbolic link at output path: {target}")
            if target.exists():
                if not target.is_file() or (version.get("bytes") is not None and target.stat().st_size != version["bytes"]) or digest(target) != sha:
                    raise FileExistsError(f"Different file already exists: {target}")
        first = output / names[0]
        if not first.exists():
            with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
                temp = Path(stream.name)
            try:
                shutil.copyfile(source, temp)
                if (version.get("bytes") is not None and temp.stat().st_size != version["bytes"]) or digest(temp) != sha:
                    raise ValueError(f"Copied archive differs: {source.name}")
                os.link(temp, first)
            finally:
                temp.unlink(missing_ok=True)
        for name in names[1:]:
            target = output / name
            if not target.exists():
                os.link(first, target)
        rows.append({"names": item["names"], "sha256": sha, "status": "verified",
                     "files": names})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if any(not path.is_dir() for path in args.sources):
        parser.error("Each source must be a directory")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    rows = collect(inventory, [p.resolve() for p in args.sources], args.output)
    verified = sum(row["status"] == "verified" for row in rows)
    print(json.dumps({"verified": verified, "expected": len(rows), "archives": rows},
                     indent=2))
    return 0 if args.allow_partial or verified == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
