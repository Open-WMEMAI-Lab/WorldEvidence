"""Download pinned checkpoints and their configuration files."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import time
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def destination(root, name):
    parts = PurePosixPath(name)
    if parts.is_absolute() or not parts.parts or ".." in parts.parts:
        raise ValueError(f"Invalid checkpoint path: {name}")
    path = root.joinpath(*parts.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Checkpoint path escapes output directory: {name}")
    return path


def matches(path, expected_sha, expected_bytes=None):
    return (path.is_file()
            and (expected_bytes is None or path.stat().st_size == expected_bytes)
            and digest(path) == expected_sha)


def acquire(url, target, expected_sha, expected_bytes=None, verify_only=False):
    if matches(target, expected_sha, expected_bytes):
        return
    if verify_only:
        raise ValueError(f"Checksum mismatch or missing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temp = None
        try:
            req = Request(url, headers={"User-Agent": "WorldEvidence"})
            with urlopen(req, timeout=90) as source, tempfile.NamedTemporaryFile(
                    dir=target.parent, prefix=target.name + ".", suffix=".part",
                    delete=False) as output:
                temp = Path(output.name)
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
            if not matches(temp, expected_sha, expected_bytes):
                raise ValueError(f"Downloaded checksum or size mismatch: {target}")
            temp.replace(target)
            return
        except Exception:
            if temp is not None:
                temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def checkpoint_files(model):
    files = list(model.get("files", []))
    for key, checksum in (("checksum_file", "checksum_sha256"),
                          ("manifest", "manifest_sha256")):
        if key in model:
            files.append({"path": model[key], "sha256": model[checksum]})
    if not files:
        raise ValueError(f"No pinned files for {model['name']}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_catalog = json.loads((ROOT / "data/manifest.json").read_text())["checkpoints"]
    models = {m["name"]: m for m in model_catalog}
    parser.add_argument("--model", required=True, choices=[*models, "all"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/checkpoints")
    parser.add_argument("--directory", help="Checkpoint directory name for one selected model")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.directory and args.model == "all":
        parser.error("--directory requires one selected model")
    selected = model_catalog if args.model == "all" else [models[args.model]]
    for model in selected:
        source, revision = model["source"], model["revision"]
        parsed = urlsplit(source)
        if (parsed.scheme != "https" or parsed.netloc != "huggingface.co"
                or not re.fullmatch("[0-9a-f]{40}", revision)
                or len(parsed.path.strip("/").split("/")) != 2):
            raise ValueError(f"Invalid publisher reference: {model['name']}")
        root = destination(args.output, args.directory or model.get("directory", model["name"].lower().replace(" ", "-")))
        for record in checkpoint_files(model):
            name = record["path"]
            sha = record["sha256"]
            if not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError(f"Invalid SHA-256: {name}")
            target = destination(root, name)
            url = f"{source}/resolve/{revision}/{quote(name, safe='/')}"
            acquire(url, target, sha, record.get("bytes"), args.verify_only)
            print(f"{target}: verified")


if __name__ == "__main__":
    main()
