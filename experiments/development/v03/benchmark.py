"""Evaluate the frozen post-calibration protocol on every simulated context."""
import argparse
import hashlib
import json
import subprocess
import importlib.metadata as md
from pathlib import Path
import numpy as np
from .calibrate import context, H, PLANS, PROBES, OFFSETS
from .protocol import worlds
from .oracle import evaluate

# Disjoint seeds for training, validation, and held-out evaluation.
DESIGN={"train":(710000,64,"train"),"validation":(720000,16,"validation"),
        "id":(730000,32,"test_id"),"mass":(740000,32,"test_mass"),
        "friction":(750000,32,"test_friction"),"joint":(760000,32,"test_joint")}
BUDGETS=(0,24,28,32,36,40,56,72)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
    t=p.with_suffix(".tmp"); t.write_text(json.dumps(v,indent=2,allow_nan=False)); t.replace(p)
def save(p,**d):
    t=p.with_suffix(".tmp")
    with t.open("wb") as f: np.savez_compressed(f,**d)
    t.replace(p)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args(); out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip():
        raise RuntimeError("Commit tracked changes first")
    manifest=dict(protocol="push-frozen-v3",git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  packages={p:md.version(p) for p in ("numpy","gymnasium","gymnasium-robotics","mujoco")},
                  design=DESIGN,worlds={s:worlds(v[2]).tolist() for s,v in DESIGN.items()},
                  plans=PLANS,probes=PROBES,offsets=OFFSETS.tolist(),horizon=H,budgets=BUDGETS)
    manifest=json.loads(json.dumps(manifest))
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest: raise RuntimeError("Different run contract")
    write(mp,manifest)
    for name,(start,count,split) in DESIGN.items():
        directory=out/name; directory.mkdir(exist_ok=True)
        for seed in range(start,start+count):
            p=directory/f"{seed}.npz"; marker=p.with_suffix(".json")
            if marker.exists():
                if not p.exists() or sha(p)!=json.loads(marker.read_text())["sha256"]: raise RuntimeError("Corrupt shard")
                continue
            d,r=context(seed,split)
            q,a=d["q"],d["a"]
            oracle=np.empty((len(PROBES),len(BUDGETS),2,3,len(OFFSETS)))
            classes=np.empty((len(PROBES),len(BUDGETS)),dtype=np.int32)
            for i,probe in enumerate(PROBES):
                for j,k in enumerate(BUDGETS):
                    for l,key in enumerate(("utility","success")):
                        v=evaluate(q[:,probe],a[:,probe],d[key].astype(float),k)
                        oracle[i,j,l]=[v["privileged"],v["bayes"],v["evidence_deficit"]]
                        classes[i,j]=v["classes"]
            d.update(oracle=oracle,classes=classes)
            save(p,**d)
            r.pop("evaluations")
            write(marker,dict(**r,sha256=sha(p)))
            print(name,seed,"utility gap",round(float(oracle[0,0,0,2].mean()),5),flush=True)
    write(out/"complete.json",dict(manifest_sha=sha(mp),contexts=sum(v[1] for v in DESIGN.values())))
if __name__=="__main__": main()
