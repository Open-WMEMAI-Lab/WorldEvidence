"""Prepare and verify the experiment workspace."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


def git_hash(kind, data):
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def blob_hash(path):
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hash(entries):
    ordered = sorted(entries, key=lambda item: item[0].encode() + (b"/" if item[1] == "tree" else b""))
    payload = b"".join(
        (b"40000 " if kind == "tree" else b"100644 ") + name.encode() + b"\0" + bytes.fromhex(sha)
        for name, kind, sha in ordered
    )
    return git_hash("tree", payload)


def path_hash(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected symbolic link: {path}")
    if path.is_file():
        return "blob", blob_hash(path)
    if path.is_dir():
        return "tree", tree_hash([(p.name, *path_hash(p)) for p in path.iterdir()])
    raise FileNotFoundError(path)


def checked_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Invalid relative path: {name}")
    return root / relative


def logical_tree_hash(records):
    root = {}
    for name, kind, sha in records:
        parts = Path(name).parts
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        if parts[-1] in node:
            raise ValueError(f"Duplicate source path: {name}")
        node[parts[-1]] = (kind, sha)

    def digest(node):
        return tree_hash([
            (name, "tree", digest(value)) if isinstance(value, dict)
            else (name, *value) for name, value in node.items()
        ])

    return digest(root)


def source_archive(root, layout):
    path = checked_path(root, layout["source_archive"]["path"])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != layout["source_archive"]["sha256"]:
        raise ValueError(f"Source archive checksum mismatch: {path}")
    return zipfile.ZipFile(path)


def verify(root, layout):
    records = []
    with source_archive(root, layout) as archive:
        expected = [entry["archive"] for entry in layout["entries"] if "archive" in entry]
        if len(expected) != len(set(expected)) or set(archive.namelist()) != set(expected):
            raise ValueError("Source archive entries differ from the manifest")
        for entry in layout["entries"]:
            if entry["type"] != "blob":
                raise ValueError(f"Unsupported source entry: {entry['path']}")
            if "source" in entry:
                source = checked_path(root, entry["source"])
                visible = entry.get("release_sha", entry["sha"])
                if path_hash(source) != ("blob", visible):
                    raise ValueError(f"Source checksum mismatch: {source}")
            if "archive" in entry:
                if git_hash("blob", archive.read(entry["archive"])) != entry["sha"]:
                    raise ValueError(f"Archived source checksum mismatch: {entry['path']}")
            elif "source" not in entry:
                raise ValueError(f"No source for {entry['path']}")
            records.append((entry["path"], "blob", entry["sha"]))
    if logical_tree_hash(records) != layout["source_tree"]:
        raise ValueError("Execution tree differs from the manifest")


def restore(root, layout, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".worldevidence-", dir=output.parent))
    try:
        with source_archive(root, layout) as archive:
            for entry in layout["entries"]:
                dst = checked_path(temporary, entry["path"])
                dst.parent.mkdir(parents=True, exist_ok=True)
                if "archive" in entry:
                    dst.write_bytes(archive.read(entry["archive"]))
                else:
                    shutil.copy2(checked_path(root, entry["source"]), dst)
        if path_hash(temporary) != ("tree", layout["source_tree"]):
            raise ValueError("Restored execution tree differs from the manifest")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def prepare_checkout(root, layout, output):
    if output.exists():
        if (output / ".git").exists():
            probe = subprocess.run(["git", "-C", str(output), "rev-parse", "HEAD^{tree}"],
                                   capture_output=True, text=True)
            changes = subprocess.run(["git", "-C", str(output), "diff", "--quiet", "HEAD", "--"])
            if probe.returncode == 0 and probe.stdout.strip() == layout["source_tree"] and changes.returncode == 0:
                return
        raise FileExistsError(f"Choose a new output directory or restore the recorded source: {output}")
    # Export the experiment sources and verify their tree.
    restore(root, layout, output)
    subprocess.run(["git", "-C", str(output), "init", "-q", "--object-format=sha1"], check=True)
    subprocess.run(["git", "-C", str(output), "config", "--local", "core.autocrlf", "false"], check=True)
    subprocess.run(["git", "-C", str(output), "add", "-f", "."], check=True)
    actual = subprocess.check_output(["git", "-C", str(output), "write-tree"], text=True).strip()
    if actual != layout["source_tree"]:
        raise ValueError("Local execution tree differs from the recorded source tree")
    subprocess.run(
        ["git", "-C", str(output), "-c", "user.name=WorldEvidence reproduction",
         "-c", "user.email=reproduction@example.invalid", "-c", "commit.gpgsign=false",
         "-c", "core.hooksPath=/dev/null", "commit", "-q",
         "-m", f"Local reproduction of source tree {layout['source_tree']}"],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify release files without exporting")
    parser.add_argument("--output", type=Path, default=Path("runs/reproduction"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    layout = json.loads((root / "config/reproduction/layout.json").read_text(encoding="utf-8"))
    verify(root, layout)
    if args.check:
        print("Source files match the execution tree.")
        return
    prepare_checkout(root, layout, args.output.resolve())
    print(f"Reproduction workspace: {args.output.resolve()}")


if __name__ == "__main__":
    main()
