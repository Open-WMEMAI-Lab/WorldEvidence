"""Locate and verify V3 inputs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

REFERENCE = "de2ca3e483a15873e6da945beaa535bcfeaa3e2106fdb9ee78f4d4943dab74cb"
LEARNED = "75bce832f6793f1520b72c35a13df51e052d623411803fe10acb9ceba4196cab"
WEIGHTS = {
    "blind-11.pt": "1a0cbd1bb36399e0fdbafa5d0b28526ac73e1177cfaeb18f7a679bb508418cc6",
    "blind-22.pt": "a6cce4d33549521d1f5adca892b8549abf3ad3278a671927ed0e28abe5072d96",
    "blind-33.pt": "182efc7911193d08b722d2a113e24b042365be7808bc0fd835619f6f8659c918",
    "history-11.pt": "5d2cd414c7ea0b52cb4f018923fce85583a792385b57f9337339f1aa45009580",
    "history-22.pt": "6137fc5537e7fd291a8095ca7ecc8752320e9aa3f7cd48ef9ffda34264d4e299",
    "history-33.pt": "f8cb32c65f31a99c895380ed7743312d2d58311488bd874679b546bb7fb0c0b1",
}
ARCHIVES = {
    53955949: ("reference", "ce5d8c8ef2aa42e7d957c0ca9706cd00f22430839830d48689e43da5e2ae6623"),
    34906998: ("learned", "403c4a32de7917ea74af9bb9752de2dd65d47c501bfe85ee2fcd316375f80f57"),
    127284646: ("learned", "272ff3d84649755d4ca1dfb253fe039707b63cad1c46c9f8a4de6f02cb105bb9"),
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root, kind):
    if kind == "learned":
        # V4 only consumes the six selected state dictionaries, not training logs.
        return all((root / n).is_file() and sha(root / n) == h for n, h in WEIGHTS.items())
    marker, digest = "manifest.json", REFERENCE
    if not (root / marker).is_file() or sha(root / marker) != digest:
        return False
    m = json.loads((root / marker).read_text())
    done = json.loads((root / "complete.json").read_text())
    audit = json.loads((root / "audit.json").read_text())
    if done != {"manifest_sha": REFERENCE, "contexts": 208} or audit["status"] != "recorded_data_audit_passed" or audit["contexts"] != 208:
        return False
    for split, (start, count, _) in m["design"].items():
        for seed in range(start, start + count):
            p = root / split / f"{seed}.npz"
            if sha(p) != json.loads(p.with_suffix(".json").read_text())["sha256"]:
                return False
    return True


def scan(root):
    seen = set()
    for directory, children, names in os.walk(root, followlinks=True):
        p = Path(directory)
        # Do not deduplicate by inode across virtual Kaggle mounts.
        key = p.resolve()
        if key in seen:
            children.clear()
            continue
        seen.add(key)
        for name in names:
            f = p / name
            if f.is_file():
                yield f


def restore_inputs(input_dir, scratch, require_learned=True):
    input_dir, scratch = Path(input_dir), Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    found = {}
    target = scratch / "verified-weights-v3"
    target.mkdir(exist_ok=True)
    by_hash = {h: n for n, h in WEIGHTS.items()}
    sizes = {169619, 169653}

    def check(root, kind):
        try:
            if verify(root, kind):
                found.setdefault(kind, root)
        except (OSError, ValueError, KeyError) as e:
            print(f"Rejected {root}: {e}", flush=True)

    def recover(blob):
        name = by_hash.get(hashlib.sha256(blob).hexdigest())
        if name is None:
            return False
        p = target / name
        t = p.with_suffix(".tmp")
        t.write_bytes(blob)
        t.replace(p)
        return True

    for kind, name in (("reference", "frozen-v3"), ("learned", "learned-v3"),
                       ("learned", "learned-v3-resumable"), ("learned", target.name)):
        check(scratch / name, kind)
    for p in sorted(scratch.glob("verified-reference-*")):
        if "reference" not in found:
            check(p, "reference")

    mounts = {}
    candidates = []
    for base in (input_dir, Path("/kaggle/working/output")):
        for p in scan(base):
            rel = p.relative_to(base)
            parts = rel.parts
            group = str(base.joinpath(*parts[:3])) if parts[0] == "datasets" else str(base / parts[0])
            mounts[group] = mounts.get(group, 0) + 1
            size = p.stat().st_size
            if p.name == "manifest.json" and "reference" not in found:
                check(p.parent, "reference")
            if p.name in WEIGHTS:
                check(p.parent, "learned")
            if size in sizes and "learned" not in found:
                if not recover(p.read_bytes()) and p.name in WEIGHTS:
                    print(f"Rejected checkpoint hash: {p}", flush=True)
            if p.suffix.lower() == ".zip" or size in ARCHIVES:
                candidates.append(p)

    for p in candidates:
        if "reference" not in found and p.stat().st_size == 53955949:
            kind, digest = ARCHIVES[53955949]
            if sha(p) == digest:
                dest = Path(tempfile.mkdtemp(prefix="verified-reference-", dir=scratch))
                with zipfile.ZipFile(p) as z:
                    z.extractall(dest)
                check(dest, "reference")
        if "learned" in found:
            continue
        try:
            with zipfile.ZipFile(p) as z:
                # Recover members by exact tensor-file hash, even in a repacked ZIP.
                for info in z.infolist():
                    if not info.is_dir() and info.file_size in sizes:
                        recover(z.read(info))
        except (OSError, zipfile.BadZipFile, RuntimeError) as e:
            print(f"Cannot read archive {p}: {e}", flush=True)
    check(target, "learned")
    for kind, root in found.items():
        print(f"Verified {kind}: {root}", flush=True)
    if "reference" not in found:
        raise RuntimeError("Verified physical reference unavailable")
    if "learned" not in found:
        print("Mounted file counts:", mounts, flush=True)
        missing = [n for n,h in WEIGHTS.items()
                   if not (target/n).is_file() or sha(target/n)!=h]
        print("Missing exact checkpoints:", missing, flush=True)
        print("Provide the six-checkpoint bundle before evaluation.", flush=True)
        if require_learned:
            raise RuntimeError("Frozen checkpoints unavailable; do not retrain")
    return found["reference"], found.get("learned")


BUNDLE_SHA = "d69abaad741fda6653754279fbf704d251a6d7d40be891e178088876859c51c6"

def recover_weight_bundle(archive, dest):
    """Restore the six original selected weights from the verified recovery ZIP."""
    archive, dest = Path(archive), Path(dest)
    if not archive.is_file() or sha(archive) != BUNDLE_SHA:
        raise RuntimeError("Missing or changed six-checkpoint recovery ZIP")
    with zipfile.ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(WEIGHTS):
            raise RuntimeError("Unexpected recovery bundle members")
        blobs = {n: z.read(n) for n in WEIGHTS}
    for n,h in WEIGHTS.items():
        if hashlib.sha256(blobs[n]).hexdigest() != h:
            raise RuntimeError(f"Wrong frozen checkpoint: {n}")
    dest.mkdir(parents=True,exist_ok=True)
    for n,blob in blobs.items():
        p = dest/n
        t = p.with_suffix(".tmp")
        t.write_bytes(blob)
        t.replace(p)
    if not verify(dest,"learned"):
        raise RuntimeError("Restored checkpoint verification failed")
    return dest


def recover_for_evaluation(input_dir, scratch):
    """Resolve actual model bytes; never return None to an evaluator."""
    import base64
    scratch = Path(scratch)
    target = scratch / "verified-weights-v3"
    bundle = scratch / "worldevidence-v3-six-checkpoints.zip"
    for root in (target, scratch/"learned-v3", scratch/"learned-v3-resumable"):
        if verify(root, "learned"):
            return root
    if bundle.is_file() and sha(bundle) == BUNDLE_SHA:
        return recover_weight_bundle(bundle, target)
    for base in (Path(input_dir), Path("/kaggle/working/output"), Path("/kaggle/working")):
        for p in scan(base):
            if p.name == "worldevidence-v3-weights.b64.txt" or p.stat().st_size == 1254407:
                try:
                    raw = base64.b64decode(b"".join(p.read_bytes().split()), validate=True)
                except ValueError:
                    continue
                if hashlib.sha256(raw).hexdigest() == BUNDLE_SHA:
                    bundle.write_bytes(raw)
                    return recover_weight_bundle(bundle, target)
            if p.stat().st_size == 928587 and sha(p) == BUNDLE_SHA:
                bundle.write_bytes(p.read_bytes())
                return recover_weight_bundle(bundle, target)
    _, learned = restore_inputs(input_dir, scratch, require_learned=False)
    if learned is None:
        raise RuntimeError("V3 checkpoints not found. Provide the verified checkpoint bundle before evaluation.")
    return learned
