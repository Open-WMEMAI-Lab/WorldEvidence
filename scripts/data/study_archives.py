"""Download and verify study bundles from the WorldEvidence artifact release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import quote, urlparse
from urllib.request import urlopen
import zipfile


BASE_URL = "https://huggingface.co/datasets/AnnyaaB/WorldEvidence-release/resolve/e08490a0a56f8e1f326645cf6c21e3477773568a"
MANIFEST = Path(__file__).resolve().parents[2] / "data/release_packages.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
        raise ValueError(f"Checksum mismatch: {path.name}")


def filename(name):
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError(f"Invalid filename: {name}")
    return name


def download(entry, base_url, cache):
    path = cache / filename(entry["file"])
    if path.exists():
        verify(path, entry)
        return path
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
        temp = Path(stream.name)
        try:
            with urlopen(base_url.rstrip("/") + "/" + quote(path.name), timeout=120) as source:
                shutil.copyfileobj(source, stream)
            stream.flush()
            verify(temp, entry)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def extract(package, entry, target, wanted):
    with zipfile.ZipFile(package) as archive:
        names = [member["name"] for member in entry["members"]]
        if len(names) != len(set(names)) or set(archive.namelist()) != set(names):
            raise ValueError(f"Unexpected archive members: {package.name}")
        for member in entry["members"]:
            if member["original_sha256"] not in wanted:
                continue
            path = target / filename(member["name"])
            if path.exists():
                verify(path, member)
                continue
            with tempfile.NamedTemporaryFile(dir=target, delete=False) as stream:
                temp = Path(stream.name)
                try:
                    with archive.open(member["name"]) as source:
                        shutil.copyfileobj(source, stream)
                    stream.flush()
                    verify(temp, member)
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--base-url", default=BASE_URL, help="Artifact record file-download URL")
    parser.add_argument("--id", nargs="+", default=["all"], help="Study IDs")
    parser.add_argument("--output", type=Path, default=Path("runs/downloads"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    requested = {study.upper() for study in args.id}
    known = set(manifest["studies"])
    if requested != {"ALL"} and not requested <= known:
        parser.error(f"Unknown study IDs: {', '.join(sorted(requested - known))}")
    wanted = set().union(*(manifest["studies"][study] for study in (known if requested == {"ALL"} else requested)))
    packages = [entry for entry in manifest["packages"] if any(m["original_sha256"] in wanted for m in entry["members"])]
    covered = {m["original_sha256"] for entry in packages for m in entry["members"]}
    if not wanted <= covered:
        raise ValueError("Distribution manifest is incomplete for the selected studies")
    if urlparse(args.base_url).scheme not in {"https", "http", "file"}:
        parser.error("Use the artifact HTTPS URL or a local file URL for testing.")
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / ".packages"
    cache.mkdir(exist_ok=True)
    for entry in packages:
        extract(download(entry, args.base_url, cache), entry, args.output, wanted)
    print(f"Verified {len(wanted)} archives across {len(packages)} study packages.")


if __name__ == "__main__":
    main()
