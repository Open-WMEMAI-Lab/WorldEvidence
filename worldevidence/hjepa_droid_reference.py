"""Reproduce the published H-JEPA, HWM and LeWM DROID open-loop reference experiment with the original held-out clips and normalization tensors."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from worldevidence.robojepa_physical import require, sha, write, read

ROOT = Path("/tmp/worldevidence-hjepa")
OUT = Path("/kaggle/working/output/hjepa-droid")
REPO = "https://github.com/kevinghst/H-JEPA.git"
PIN = "97054ecaff83e13839195ec4b92d74c08a0127c5"
HF = "jepa-world-models/h-jepa"
MODELS = {"lewm": "flat", "hwm_l2": "l2", "hjepa_l2": "l2"}
SEEDS = (1, 1000, 10000)
PLAN_SEEDS = (1, 2, 3)


def source():
    root = ROOT / "source"
    if not root.exists():
        subprocess.run(["git","clone",REPO,str(root)],check=True)
        subprocess.run(["git","-C",str(root),"checkout","--detach",PIN],check=True)
    require(subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==PIN,"Wrong H-JEPA source")
    require(not subprocess.check_output(["git","-C",str(root),"status","--porcelain","--untracked-files=no"],text=True).strip(),"Modified publisher source")
    return root


def prepare():
    from huggingface_hub import HfApi, hf_hub_download
    source()
    lockpath = OUT/"source-lock.json"
    previous = read(lockpath) if lockpath.exists() else None
    api = HfApi()
    files = {}
    revisions = {}
    for kind in ("dataset","model"):
        revision = previous["revisions"][kind] if previous else None
        info = (api.dataset_info if kind=="dataset" else api.model_info)(HF,revision=revision,files_metadata=True)
        revisions[kind] = info.sha
        entries = {x.rfilename:x for x in info.siblings}
        wanted = ["droid/droid_raw_eval16.tar","droid/SHA256SUMS"] if kind=="dataset" else [
            f"droid/droid_{m}/seed{s}/{name}" for m,s in itertools.product(MODELS,SEEDS)
            for name in (f"droid_{m}_object.ckpt","normalizer.pt")]
        for name in wanted:
            require(name in entries,"Publisher release file missing: "+name)
            local = ROOT if kind=="dataset" else ROOT/"ckpts"
            p = Path(hf_hub_download(HF,name,repo_type=kind,revision=info.sha,local_dir=local))
            entry = entries[name]
            require(p.stat().st_size==entry.size,"Incomplete publisher file")
            digest = sha(p)
            if entry.lfs:
                require(digest==entry.lfs.sha256,"Publisher LFS digest mismatch")
            else:
                h = hashlib.sha1((f"blob {p.stat().st_size}\0").encode())
                with p.open("rb") as stream:
                    for block in iter(lambda:stream.read(2**20),b""):
                        h.update(block)
                require(h.hexdigest()==entry.blob_id,"Publisher Git blob mismatch")
            files[str(p.relative_to(ROOT))] = digest
    lock = dict(source=PIN,revisions=revisions,files=files)
    require(previous is None or previous==lock,"Publisher lock changed")
    write(lockpath,lock)
    archive = ROOT/"droid/droid_raw_eval16.tar"
    checks = (ROOT/"droid/SHA256SUMS").read_text().splitlines()
    expected = [line.split()[0] for line in checks if line.split() and line.split()[-1].lstrip("*").endswith(archive.name)]
    require(expected==[sha(archive)],"Official evaluation tar checksum mismatch")
    with tarfile.open(archive) as tar:
        dest = ROOT/"droid"
        # Original recordings only: reject traversal, link and special entries.
        members = tar.getmembers()
        require(all((dest/m.name).resolve().is_relative_to(dest.resolve()) and (m.isdir() or m.isfile()) for m in members),"Unsafe publisher archive member")
        require(shutil.disk_usage(dest).free>sum(m.size for m in members)+2**28,"Insufficient scratch space")
        tar.extractall(dest,members=members)
    return lock


def validate_lock():
    lock = read(OUT/"source-lock.json")
    require(lock["source"]==PIN,"Source pin mismatch")
    for path,h in lock["files"].items():
        require(sha(ROOT/path)==h,"Source changed: "+path)
    return lock


def main():
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=("prepare","run","audit"))
    a.add_argument("--model",choices=tuple(MODELS))
    q=a.parse_args()
    if q.stage=="prepare":
        prepare(); return
    src=source()
    lock=validate_lock()
    if q.stage=="run":
        require(q.model is not None,"Specify native model")
        m=q.model; plan=MODELS[m]
        env=dict(os.environ,HJEPA_HOME=str(ROOT),HF_HOME=str(ROOT/"hf"),TMPDIR=str(ROOT))
        for s,ps in itertools.product(SEEDS,PLAN_SEEDS):
            ckpt=ROOT/"ckpts/droid"/f"droid_{m}"/f"seed{s}"/f"droid_{m}_object.ckpt"
            dest=OUT/m/f"seed{s}"/f"plan_seed{ps}"
            dest.mkdir(parents=True,exist_ok=True)
            receipt=dest/"receipt.json"
            if receipt.exists():
                require(read(receipt)==dict(lock=sha(OUT/"source-lock.json"),csv=sha(dest/"eval.csv")),"Existing evaluation changed")
                continue
            require(not (dest/"eval.csv").exists(),"Unverified previous evaluation; preserve it separately")
            subprocess.run([sys.executable,"eval.py","--config-name",f"droid_{plan}",
                            f"policy={ckpt}",f"seed={ps}",f"output.dir={dest}",
                            f"hydra.run.dir={dest/'hydra'}"],cwd=src/"h_jepa",env=env,check=True)
            require((dest/"eval.csv").is_file(),"Native output not produced")
            write(receipt,dict(lock=sha(OUT/"source-lock.json"),csv=sha(dest/"eval.csv")))
        return
    result={}
    for m in MODELS:
        values=[]
        for s in SEEDS:
            scores=[]
            for ps in PLAN_SEEDS:
                dest=OUT/m/f"seed{s}"/f"plan_seed{ps}"
                require(read(dest/"receipt.json")==dict(lock=sha(OUT/"source-lock.json"),csv=sha(dest/"eval.csv")),"Unverified native output")
                with (dest/"eval.csv").open() as f:
                    rows=list(csv.DictReader(f))
                require(len(rows)==1,"Unexpected publisher aggregate format")
                val=float(rows[0]["frechet/skill_mean"])
                require(math.isfinite(val) and 0<=val<=1,"Invalid publisher fidelity")
                scores.append(val)
            values.append(dict(model_seed=s,planner_seed_scores=scores,mean=sum(scores)/len(scores)))
        result[m]=values
    write(OUT/"audit.json",dict(status="native_published_droid_planning_reference",models=result,source_lock=lock,
                                limits="Original DROID offline reference, not physical task success or new hardware; three model seeds, 16 recorded clips, three planner seeds per model seed."))


if __name__=="__main__":
    main()
