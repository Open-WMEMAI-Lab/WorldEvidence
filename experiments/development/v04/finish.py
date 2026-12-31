"""Complete V4 with original verified weights and collected physics trajectories."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from .restore_v3 import restore_inputs, recover_weight_bundle, verify, sha, BUNDLE_SHA

ARTIFACT = "artifacts/worldevidence-v3-six-checkpoints.zip"


def weights(repo, scratch, input_dir):
    dest = scratch / "verified-weights-v3"
    if verify(dest, "learned"):
        return dest
    archive = scratch / "worldevidence-v3-six-checkpoints.zip"
    if archive.is_file() and sha(archive) == BUNDLE_SHA:
        return recover_weight_bundle(archive, dest)
    bundled = repo / ARTIFACT
    if bundled.is_file():
        if sha(bundled) != BUNDLE_SHA:
            raise RuntimeError("Bundled V3 checkpoint archive checksum mismatch")
        return recover_weight_bundle(bundled, dest)
    _, learned = restore_inputs(input_dir, scratch, require_learned=False)
    if learned is None or not verify(learned, "learned"):
        raise RuntimeError(f"V3 checkpoints unavailable. Supply the recorded checkpoint archive in {ARTIFACT} or the input directory.")
    return learned


def check_results(data, out):
    m = json.loads((data / "manifest.json").read_text())
    done = json.loads((out / "complete.json").read_text())
    if done["status"] != "frozen_checkpoint_v4_evaluation" or done["data_manifest_sha"] != sha(data / "manifest.json"):
        raise RuntimeError("Evaluation completion contract mismatch")
    summary = json.loads((out / "summary.json").read_text())
    if set(summary) != set(m["design"]):
        raise RuntimeError("Missing cohort summary")
    totals = {}
    for split, (_, count, _) in m["design"].items():
        for kind, fields, n in (
            ("neural", ("context", "probe", "budget", "goal", "mode", "seed"),
             count * len(m["probes"]) * len(m["budgets"]) * len(m["offsets"]) * 6),
            ("empirical", ("context", "probe", "budget", "mode", "rule"),
             count * len(m["probes"]) * len(m["budgets"]) * 4),
        ):
            seen = set()
            p = out / f"{split}-{kind}.csv"
            with p.open(newline="") as f:
                for row in csv.DictReader(f):
                    if row["split"] != split or not all(0 <= float(row[k]) <= 1 for k in ("utility", "success")):
                        raise RuntimeError(f"Invalid outcome in {p}")
                    key = tuple(row[k] for k in fields)
                    if key in seen:
                        raise RuntimeError(f"Duplicate record in {p}")
                    seen.add(key)
            if len(seen) != n:
                raise RuntimeError(f"{p}: expected {n} records, found {len(seen)}")
            totals[kind] = totals.get(kind, 0) + n
    (out / "result_integrity.json").write_text(json.dumps(totals, indent=2))
    print("Verified result counts:", totals, flush=True)


def pack(out, archive):
    archive.parent.mkdir(parents=True, exist_ok=True)
    temp = archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix != ".tmp":
                z.write(p, p.name)
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise RuntimeError("Archive integrity failure")
    temp.replace(archive)


def main():
    ap = argparse.ArgumentParser()
    for name in ("reference", "data", "out", "archive", "scratch"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--input", type=Path, default=Path("/kaggle/input"))
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    a.scratch.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    # Invalidate stale completion before attempting evaluation.
    (a.out / "complete.json").unlink(missing_ok=True)
    (a.out / "result_integrity.json").unlink(missing_ok=True)
    learned = weights(repo, a.scratch, a.input)
    print("All six original weights verified:", learned, flush=True)
    try:
        subprocess.run([sys.executable, "-u", "-m", "worldevidence.confirm_eval",
                        "--reference", str(a.reference), "--data", str(a.data),
                        "--learned", str(learned), "--out", str(a.out),
                        "--device", "cpu"], cwd=repo, check=True)
        check_results(a.data, a.out)
        pack(a.out, a.archive)
        print("Complete evidence:", a.archive, "SHA256:", sha(a.archive), flush=True)
    except BaseException:
        pack(a.out, a.archive.with_name(a.archive.stem + "-partial.zip"))
        raise


if __name__ == "__main__":
    main()
