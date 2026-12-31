"""Collect new FetchPush confirmatory cohorts with the fixed V3 controller."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import importlib.metadata as md
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
from .benchmark import BUDGETS, H, PLANS, PROBES, OFFSETS, sha, write, save
from .calibrate import context, rollout
from .physics import FetchWorld
from .protocol import worlds, decode
from .oracle import evaluate
from .resume import git, valid, SCIENCE, SOURCES

DESIGN={
    "id":(810000,32,"test_id"), "mass":(820000,32,"test_mass"),
    "friction":(830000,32,"test_friction"), "joint":(840000,32,"test_joint"),
    "interpolation":(850000,32,"interpolation"),
    "new_joint":(860000,32,"new_joint"),
}
NOVEL={"interpolation":list(itertools.product((1.,1.25),(.45,.70))),
       "new_joint":list(itertools.product((2.,3.25),(.18,1.10)))}
PACKAGES={"numpy":"1.26.4","gymnasium":"1.2.0","gymnasium-robotics":"1.4.0","mujoco":"3.2.7"}

def parameters(split):
    return np.asarray(NOVEL[split],dtype=np.float64) if split in NOVEL else worlds(split)

def contract():
    if git("status","--porcelain","--untracked-files=no") or git("diff",SCIENCE,"HEAD","--",*SOURCES):
        raise RuntimeError("Frozen V3 sources modified")
    actual={p:md.version(p) for p in PACKAGES}
    if actual!=PACKAGES: raise RuntimeError(f"Physics versions differ: {actual}")
    return json.loads(json.dumps(dict(protocol="push-confirm-v4",git=git("rev-parse","HEAD"),
        parent_science=SCIENCE,packages=actual,design=DESIGN,
        worlds={s:parameters(v[2]).tolist() for s,v in DESIGN.items()},
        plans=PLANS,probes=PROBES,offsets=OFFSETS.tolist(),horizon=H,budgets=BUDGETS)))

def novel_context(seed,split):
    params=parameters(split)
    rows=[]; centers=[]; sizes=[]
    for mass,friction in params:
        w=FetchWorld(float(mass),float(friction))
        try:
            rs=[rollout(w,seed,p) for p in PLANS]
            repeat=rollout(w,seed,PLANS[PROBES[1]])
            for key in repeat:
                np.testing.assert_array_equal(repeat[key],rs[PROBES[1]][key])
            rows.append(rs)
            centers.append(w.data.geom_xpos[w.table_geom].copy())
            sizes.append(w.model.geom_size[w.table_geom].copy())
        finally:
            w.close()
    d={k:np.stack([[r[k] for r in rs] for rs in rows]) for k in rows[0][0]}
    assert np.all(d["q"][:,:,0]==d["q"][0,0,0])
    assert np.allclose(centers,centers[0]) and np.allclose(sizes,sizes[0])
    xyz=d["raw"][:,:,-1,3:6]
    center,size=np.asarray(centers[0]),np.asarray(sizes[0])
    goals=decode(d["q"][0,0,0])[3:5]+OFFSETS
    supported=(d["table"][:,:,-1]>0)&np.all(np.abs(xyz[:,:,:2]-center[:2])<=size[:2],axis=-1)
    dist=np.linalg.norm(xyz[:,:,None,:2]-goals,axis=-1)
    d.update(params=params,goals=goals,supported=supported,table_center=center,table_size=size,
             utility=np.maximum(0,1-dist/.20)*supported[...,None],
             success=((dist<=.03)&supported[...,None]).astype(float))
    return d,dict(seed=seed,supported_fraction=float(supported.mean()),
        contact_rollouts=int((d["robot"].sum(-1)>0).sum()),
        max_terminal_motion_m=float(np.linalg.norm(xyz-d["raw"][:,:,0,3:6],axis=-1).max()))

def task(root,name,seed):
    start,count,split=DESIGN[name]
    assert start<=seed<start+count
    p=root/name/f"{seed}.npz"
    if valid(p): return
    d,r=novel_context(seed,split) if split in NOVEL else context(seed,split)
    r.pop("evaluations",None)
    oracle=np.empty((len(PROBES),len(BUDGETS),2,3,len(OFFSETS)))
    classes=np.empty((len(PROBES),len(BUDGETS)),dtype=np.int32)
    for i,probe in enumerate(PROBES):
        for j,k in enumerate(BUDGETS):
            for l,key in enumerate(("utility","success")):
                v=evaluate(d["q"][:,probe],d["a"][:,probe],d[key],k)
                oracle[i,j,l]=[v["privileged"],v["bayes"],v["evidence_deficit"]]
                classes[i,j]=v["classes"]
    save(p,**dict(d,oracle=oracle,classes=classes))
    write(p.with_suffix(".json"),dict(r,sha256=sha(p)))

def jobs(root):
    return [(s,i,root/s/f"{i}.npz") for s,(start,n,_) in DESIGN.items() for i in range(start,start+n)]

def snapshot(root,archive):
    alljobs=jobs(root)
    done=[p for _,_,p in alljobs if valid(p)]
    if len(done)==len(alljobs):
        write(root/"complete.json",dict(manifest_sha=sha(root/"manifest.json"),contexts=len(done)))
    elif (root/"complete.json").exists(): raise RuntimeError("Invalid completion marker")
    write(root/"checkpoint.json",dict(completed=len(done),total=len(alljobs)))
    archive.parent.mkdir(parents=True,exist_ok=True)
    temp=archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
        files=[root/n for n in ("manifest.json","checkpoint.json","complete.json","audit.json")]
        for p in files+done+[p.with_suffix(".json") for p in done]:
            if p.exists(): z.write(p,p.relative_to(root))
    os.replace(temp,archive)
    print(f"Saved {len(done)}/{len(alljobs)} contexts: {archive}",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--limit",type=int,default=32)
    ap.add_argument("--task",nargs=2)
    a=ap.parse_args(); root=a.out.resolve()
    if a.task:
        task(root,a.task[0],int(a.task[1])); return
    if not a.archive or a.workers<1 or a.limit<0: ap.error("Invalid execution settings")
    root.mkdir(parents=True,exist_ok=True)
    for s in DESIGN: (root/s).mkdir(exist_ok=True)
    m=contract(); mp=root/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=m: raise RuntimeError("Different V4 run contract")
    if not mp.exists(): write(mp,m)
    snapshot(root,a.archive)
    todo=[(s,i) for s,i,p in jobs(root) if not valid(p)][:a.limit]
    def work(job):
        s,i=job
        env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        subprocess.run([sys.executable,"-u","-m","worldevidence.confirm","--out",str(root),
                        "--task",s,str(i)],env=env,check=True,timeout=300)
        print("Completed",s,i,flush=True)
    for i in range(0,len(todo),a.workers):
        group=todo[i:i+a.workers]
        print("Running",group,flush=True)
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                pending={pool.submit(work,j) for j in group}
                started=time.monotonic()
                while pending:
                    done,pending=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
                    for future in done: future.result()
                    if pending: print(f"Physics running: {len(pending)} contexts, {time.monotonic()-started:.0f}s",flush=True)
        finally:
            snapshot(root,a.archive)
    if (root/"complete.json").exists():
        subprocess.run([sys.executable,"-m","worldevidence.audit","--data",str(root)],check=True)
        snapshot(root,a.archive)
if __name__=="__main__": main()
