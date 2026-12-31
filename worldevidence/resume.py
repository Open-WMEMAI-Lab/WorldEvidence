"""Execute the frozen V3 protocol in parallel."""
import argparse
import concurrent.futures as cf
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
import numpy as np
from .benchmark import DESIGN, BUDGETS, H, PLANS, PROBES, OFFSETS, context, worlds, evaluate, sha, write, save

SCIENCE = "9c3a8c66f71be5c8739c5d66585295e4cca7d6e9"
SOURCES = ["worldevidence/"+p+".py" for p in ("benchmark","calibrate","physics","protocol","oracle","audit","summarize")]
def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()

def contract():
    if git("status","--porcelain","--untracked-files=no") or git("diff",SCIENCE,"HEAD","--",*SOURCES):
        raise RuntimeError("Frozen scientific source differs; refuse to mix datasets")
    return json.loads(json.dumps(dict(protocol="push-frozen-v3",git=SCIENCE,
        packages={p:md.version(p) for p in ("numpy","gymnasium","gymnasium-robotics","mujoco")},
        design=DESIGN,worlds={s:worlds(v[2]).tolist() for s,v in DESIGN.items()},
        plans=PLANS,probes=PROBES,offsets=OFFSETS.tolist(),horizon=H,budgets=BUDGETS)))

def valid(p):
    m=p.with_suffix(".json")
    if not m.exists(): return False
    if not p.exists() or sha(p)!=json.loads(m.read_text())["sha256"]:
        raise RuntimeError(f"Corrupt shard: {p}")
    return True

def task(root,name,seed):
    start,count,split=DESIGN[name]
    if not start<=seed<start+count: raise ValueError("Invalid seed")
    p=root/name/f"{seed}.npz"
    if valid(p): return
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
    save(p,**d); r.pop("evaluations")
    write(p.with_suffix(".json"),dict(**r,sha256=sha(p)))

def paths(root):
    return [(name,seed,root/name/f"{seed}.npz") for name,(start,count,_) in DESIGN.items()
            for seed in range(start,start+count)]

def snapshot(root,archive):
    items=[p for _,_,p in paths(root) if valid(p)]
    if len(items)==len(paths(root)):
        write(root/"complete.json",dict(manifest_sha=sha(root/"manifest.json"),contexts=len(items)))
    elif (root/"complete.json").exists():
        raise RuntimeError("Incomplete data with completion marker")
    write(root/"checkpoint.json",dict(completed=len(items),total=len(paths(root)),
        scientific_commit=SCIENCE,runner_commit=git("rev-parse","HEAD")))
    archive.parent.mkdir(parents=True,exist_ok=True)
    temp=archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
        for p in [root/"manifest.json",root/"checkpoint.json",root/"complete.json",*items,
                  *(p.with_suffix(".json") for p in items)]:
            if p.exists(): z.write(p,p.relative_to(root))
    os.replace(temp,archive)
    print(f"Saved {len(items)}/{len(paths(root))} contexts: {archive}",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True); ap.add_argument("--archive",type=Path)
    ap.add_argument("--limit",type=int,default=16); ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--timeout",type=int,default=300); ap.add_argument("--task",nargs=2)
    args=ap.parse_args(); root=args.out.resolve()
    if args.task:
        task(root,args.task[0],int(args.task[1])); return
    if not args.archive or args.limit<0 or args.workers<1 or args.timeout<1: ap.error("Invalid execution settings")
    root.mkdir(parents=True,exist_ok=True)
    for name in DESIGN: (root/name).mkdir(exist_ok=True)
    m=contract(); mp=root/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=m: raise RuntimeError("Different frozen run contract")
    if not mp.exists(): write(mp,m)
    snapshot(root,args.archive)
    todo=[(name,seed) for name,seed,p in paths(root) if not valid(p)][:args.limit]
    # Each context has its own process, timeout and atomic shard marker.
    def work(job):
        name,seed=job
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        subprocess.run([sys.executable,"-u","-m","worldevidence.resume","--out",str(root),
                        "--task",name,str(seed)],env=env,check=True,timeout=args.timeout)
        return name,seed
    # Bounded groups; snapshot after each group even on failure.
    for i in range(0,len(todo),args.workers):
        jobs=todo[i:i+args.workers]; print("Starting",jobs,flush=True)
        started=time.monotonic()
        try:
            with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
                pending={pool.submit(work,j) for j in jobs}
                while pending:
                    done,pending=cf.wait(pending,timeout=10,return_when=cf.FIRST_COMPLETED)
                    if not done: print(f"Physics running: {len(pending)} contexts, {time.monotonic()-started:.0f}s",flush=True)
                    for f in done: print("Completed",f.result(),flush=True)
        finally:
            snapshot(root,args.archive)
if __name__=="__main__": main()
