"""Collect uninterrupted probe-and-task trajectories."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
import mujoco
from .physics import FetchWorld
from .calibrate import action, PLANS as V3_PLANS, PROBES as V3_PROBES, OFFSETS
from .protocol import quantize, decode, worlds
from .benchmark import sha, write, save
from .resume import git, valid, SCIENCE, SOURCES
from .confirm import PACKAGES
import importlib.metadata as md

H=112; K=40; TASK_H=72
PLANS=[p for p in V3_PLANS if p[3] in (0.,.85)]
ARMS=("direct","idle","contact_x","contact_y")
PROBE_PLANS=[V3_PLANS[i] for i in V3_PROBES]
DESIGN={"train":(910000,24,"train"),"validation":(920000,8,"validation"),
        "id":(930000,16,"test_id"),"mass":(940000,16,"test_mass"),
        "friction":(950000,16,"test_friction"),"joint":(960000,16,"test_joint"),
        "new_joint":(970000,16,"new_joint")}
FRAME_STEPS=(0,8,16,24,32,40)
STATE=mujoco.mjtState.mjSTATE_INTEGRATION
def params(s):
    return np.array([[m,f] for m in (2.,3.25) for f in (.18,1.10)]) if s=="new_joint" else worlds(s)
def state(w):
    x=np.empty(mujoco.mj_stateSize(w.model,STATE))
    mujoco.mj_getState(w.model,w.data,x,STATE)
    return x
def episode(w,seed,arm,plan):
    obs,_=w.env.reset(seed=int(seed))
    q=[quantize(obs)];raw=[np.asarray(obs["observation"][:6],float).copy()]
    aa=[];rc=[];tc=[];fr=[];times=[float(w.data.time)]
    frames=[state(w)]
    anchor=q[0]
    for t in range(H):
        if arm==0:
            a=action(plan,t,anchor,q[-1]) if t<TASK_H else np.zeros(4)
        elif t<K:
            a=action(PROBE_PLANS[arm-1],t,q[0],q[-1])
        else:
            if t==K: anchor=q[-1].copy()
            a=action(plan,t-K,anchor,q[-1])
        obs,_,term,trunc,_=w.env.step(a)
        if term or trunc: raise RuntimeError("Unexpected end before 112 steps")
        q.append(quantize(obs));raw.append(np.asarray(obs["observation"][:6],float).copy())
        aa.append(a);times.append(float(w.data.time))
        r,b,c=0,0,[]
        for contact in w.data.contact[:w.data.ncon]:
            pair={int(contact.geom1),int(contact.geom2)}
            if w.object_geom in pair and pair&w.robot_geoms:r+=1
            if pair=={w.object_geom,w.table_geom}:b+=1;c.append(float(contact.friction[0]))
        rc.append(r);tc.append(b);fr.append(np.mean(c) if c else np.nan)
        if t+1 in FRAME_STEPS:frames.append(state(w))
    d=dict(q=np.stack(q),raw=np.stack(raw),a=np.stack(aa),robot=np.array(rc),
           table=np.array(tc),friction=np.array(fr),time=np.array(times),states=np.stack(frames))
    if not np.isfinite(d["raw"]).all() or not np.isfinite(d["a"]).all():raise RuntimeError("Invalid trajectory")
    np.testing.assert_allclose(np.diff(d["time"]),w.base.dt,atol=1e-9,rtol=0)
    f=d["friction"][np.isfinite(d["friction"])]
    if len(f):np.testing.assert_allclose(f,w.parameters[1],atol=1e-6)
    return d
def context(seed,split):
    rows=[];centers=[];sizes=[]
    for mass,friction in params(split):
        w=FetchWorld(float(mass),float(friction))
        try:
            arms=[]
            for arm in range(len(ARMS)):
                runs=[episode(w,seed,arm,p) for p in PLANS]
                repeat=episode(w,seed,arm,PLANS[0])
                for key in repeat:np.testing.assert_array_equal(repeat[key],runs[0][key])
                if arm:
                    for r in runs:
                        for key in ("q","raw","time"):np.testing.assert_array_equal(r[key][:K+1],runs[0][key][:K+1])
                        for key in ("a","robot","table","friction"):np.testing.assert_array_equal(r[key][:K],runs[0][key][:K])
                        np.testing.assert_array_equal(r["states"],runs[0]["states"])
                arms.append(runs)
            rows.append(arms)
            centers.append(w.data.geom_xpos[w.table_geom].copy());sizes.append(w.model.geom_size[w.table_geom].copy())
        finally:w.close()
    d={key:np.stack([[[r[key] for r in arm] for arm in w] for w in rows]) for key in rows[0][0][0]}
    assert np.all(d["q"][:,:,:,0]==d["q"][0,0,0,0])
    assert np.allclose(centers,centers[0]) and np.allclose(sizes,sizes[0])
    center,size=np.asarray(centers[0]),np.asarray(sizes[0])
    goals=decode(d["q"][0,0,0,0])[3:5]+OFFSETS
    xyz=d["raw"][:,:,:,-1,3:6]
    ok=(d["table"][:,:,:,-1]>0)&np.all(np.abs(xyz[...,:2]-center[:2])<=size[:2],axis=-1)
    dist=np.linalg.norm(xyz[:,:,:,None,:2]-goals,axis=-1)
    d.update(params=params(split),goals=goals,table_center=center,table_size=size,supported=ok,
             utility=np.maximum(0,1-dist/.20)*ok[...,None],success=((dist<=.03)&ok[...,None]).astype(float))
    return d
def manifest():
    if git("status","--porcelain","--untracked-files=no") or git("diff",SCIENCE,"HEAD","--",*SOURCES):raise RuntimeError("Frozen physics changed")
    actual={p:md.version(p) for p in PACKAGES}
    if actual!=PACKAGES:raise RuntimeError(f"Physics versions: {actual}")
    return json.loads(json.dumps(dict(protocol="live-push-v5",git=git("rev-parse","HEAD"),packages=actual,
        design=DESIGN,worlds={s:params(v[2]).tolist() for s,v in DESIGN.items()},arms=ARMS,plans=PLANS,
        horizon=H,probe_budget=K,task_budget=TASK_H,offsets=OFFSETS.tolist(),frame_steps=FRAME_STEPS)))
def jobs(root):
    return [(s,i,root/s/f"{i}.npz") for s,(start,n,_) in DESIGN.items() for i in range(start,start+n)]
def task(root,s,i):
    start,n,split=DESIGN[s];assert start<=i<start+n
    p=root/s/f"{i}.npz"
    if valid(p):return
    d=context(i,split);save(p,**d);write(p.with_suffix(".json"),dict(seed=i,sha256=sha(p)))
def snapshot(root,archive):
    alljobs=jobs(root);done=[p for _,_,p in alljobs if valid(p)]
    if len(done)==len(alljobs):write(root/"complete.json",dict(manifest_sha=sha(root/"manifest.json"),contexts=len(done)))
    write(root/"checkpoint.json",dict(completed=len(done),total=len(alljobs)))
    archive.parent.mkdir(parents=True,exist_ok=True);temp=archive.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
        for p in [root/"manifest.json",root/"checkpoint.json",root/"complete.json",*done,*(p.with_suffix(".json") for p in done)]:
            if p.is_file():z.write(p,p.relative_to(root))
    os.replace(temp,archive);print(f"Saved {len(done)}/{len(alljobs)} contexts",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);ap.add_argument("--archive",type=Path)
    ap.add_argument("--limit",type=int,default=8);ap.add_argument("--workers",type=int,default=2);ap.add_argument("--task",nargs=2)
    a=ap.parse_args();root=a.out.resolve()
    if a.task:task(root,a.task[0],int(a.task[1]));return
    if a.archive is None or a.limit<0 or a.workers<1:ap.error("Invalid execution settings")
    root.mkdir(parents=True,exist_ok=True)
    for s in DESIGN:(root/s).mkdir(exist_ok=True)
    m=manifest();mp=root/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=m:raise RuntimeError("Different V5 contract; do not mix runs")
    if not mp.exists():write(mp,m)
    todo=[(s,i) for s,i,p in jobs(root) if not valid(p)][:a.limit]
    def work(j):
        s,i=j;env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        subprocess.run([sys.executable,"-u","-m","worldevidence.live","--out",str(root),"--task",s,str(i)],env=env,check=True,timeout=600)
        print("Completed",s,i,flush=True)
    snapshot(root,a.archive)
    for i in range(0,len(todo),a.workers):
        try:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                pending={pool.submit(work,j) for j in todo[i:i+a.workers]};t=time.monotonic()
                while pending:
                    done,pending=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
                    for f in done:f.result()
                    if pending:print(f"Physics running: {len(pending)} contexts, {time.monotonic()-t:.0f}s",flush=True)
        finally:snapshot(root,a.archive)
if __name__=="__main__":main()
