"""Evaluate factual action conditioning on TriFinger Push and Lift recordings."""
import argparse
import hashlib
import itertools
import json
import os
import shutil
from pathlib import Path
import numpy as np
from .real_v9 import UPSTREAM, SEEDS, download, digest, write, save, pca, regression, ones
from .real_v10 import features, solve, SCALE
from .trifinger_episodes import episode_bounds, window_steps

TASKS=("lift","push")
SCOPES=("push_within","lift_to_push")
HORIZONS=(16,64)
LAM=(.01,.1)
GRID=np.linspace(0,1,5)
ARMS=("persistence","constant_velocity","blind","action","global","motion_only","residual_only","local")
MARGIN=.0005

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def read(p): return json.loads(p.read_text())

def code():
    return {n:digest(Path(__file__).with_name(n)) for n in
            ("real_v12.py","real_v11.py","real_v10.py","real_v9.py","trifinger_episodes.py")}

def prepare(task,root,out):
    import yaml,zarr
    name=f"trifinger-cube-{task}-real-expert-v0"
    base="https://robots.real-robot-challenge.com/public/trifinger_rl_datasets/"+name+".zarr/"
    root.mkdir(parents=True,exist_ok=True)
    manifest=root/"dataset.yaml"; download(base+"dataset.yaml",manifest)
    m=yaml.safe_load(manifest.read_text()); hs=m["md5_hash_parts"]; md5=m["md5_hash_complete"]
    check(len(hs)==m["n_parts"] and len(hs)>0 and len(md5)==32,"Invalid publisher manifest")
    raw=root/"data.mdb"
    if not raw.is_file() or digest(raw,"md5")!=md5:
        part=root/"data.tmp"
        with part.open("wb") as dst:
            for i,h in enumerate(hs):
                f=root/f"part_{i:03d}";download(base+f.name,f,h)
                with f.open("rb") as src:shutil.copyfileobj(src,dst,4*1024**2)
                print("Verified publisher part",i+1,"/",len(hs),flush=True)
        check(digest(part,"md5")==md5,"Publisher complete MD5 mismatch")
        os.replace(part,raw)
        for i in range(len(hs)):(root/f"part_{i:03d}").unlink(missing_ok=True)
    contract=dict(dataset=name,url=base,upstream=UPSTREAM,source_sha=digest(raw),
                  publisher_manifest_sha=digest(manifest),code=code(),history=8,horizons=list(HORIZONS),stride=80)
    marker=out/"prepared.json"
    if marker.exists():
        check(verified(out,task)["contract"]==contract,"Prepared contract changed")
        return
    store=zarr.LMDBStore(str(root),readonly=True,lock=False)
    try:
        db=zarr.open_group(store=store,mode="r");obs,act=db["observations"],db["actions"];n=len(obs)
        lift=task=="lift";dim=139 if lift else 97;ri=120 if lift else 78
        pos=slice(63,66) if lift else slice(42,45)
        goal=slice(66,90) if lift else slice(45,48)
        check(obs.shape==(n,dim) and act.shape==(n,9),f"Unexpected {task} layout {obs.shape} {act.shape}")
        starts,ends,bound=episode_bounds(db["timeouts"][:],n,db["episode_ends"][:] if "episode_ends" in db else None)
        check(bound["unmarked_tail_rows"]<=.05*n,"Excess unmarked source tail")
        fields={k:[] for k in ("x","a","y","episode","robot","step")};spans=[]
        for e,(lo,hi) in enumerate(zip(starts,ends)):
            s=np.asarray(obs[int(lo):int(hi)+1],np.float32);a=np.asarray(act[int(lo):int(hi)+1],np.float32)
            t=window_steps(len(s),horizon=64,stride=80)
            span=dict(episode=e,start=int(lo),end=int(hi),rows=len(s),windows=len(t));spans.append(span)
            if not np.isfinite(s).all() or not np.isfinite(a).all() or len(t)==0:
                span.update(status="excluded",reason="nonfinite or no full window");continue
            r=int(s[0,ri]);check(1<=r<=20 and np.all(s[:,ri]==r),"Inconsistent robot identity")
            if lift:np.testing.assert_allclose(s[:,:24],s[:,35:59],atol=1e-5,rtol=0)
            else:np.testing.assert_allclose(s[:,:3],s[:,pos],atol=1e-5,rtol=0)
            check(np.allclose(s[:,goal],s[0,goal],atol=1e-6,rtol=0),"Goal changed inside episode")
            q=np.column_stack((s[:,24:66],s[:,90:120],s[:,121:])) if lift else np.column_stack((s[:,3:45],s[:,48:78],s[:,79:]))
            check(q.shape[1]==90,"Common sensor layout mismatch")
            np.testing.assert_array_equal(q[:,39:42],s[:,pos])
            vals=(np.column_stack((q[t],q[t]-q[t-8])),a[t[:,None]+np.arange(64)].reshape(len(t),576),
                  np.stack([s[t+h,pos]-s[t,pos] for h in HORIZONS],axis=1),np.full(len(t),e),np.full(len(t),r),t)
            for k,v in zip(fields,vals):fields[k].append(v)
            h=hashlib.sha256();h.update(s.tobytes());h.update(a.tobytes());span.update(status="included",robot=r,episode_sha=h.hexdigest())
            if (e+1)%256==0:print(task,e+1,"/",len(ends),flush=True)
        check(fields["x"] and sum(v["status"]=="excluded" for v in spans)<=.05*len(spans),"Excess exclusions")
        d={k:np.concatenate(v) for k,v in fields.items()};robots=sorted(map(int,np.unique(d["robot"])))
        check(len(robots)>=3,"Need at least three robot identities")
        out.mkdir(parents=True,exist_ok=True);save(out/"windows.npz",**d)
        write(out/"boundaries.json",dict(audit=bound,spans=spans));shutil.copy2(manifest,out/"publisher-dataset.yaml")
        write(marker,dict(contract=contract,windows_sha=digest(out/"windows.npz"),boundary_sha=digest(out/"boundaries.json"),
                          transitions=n,episodes=len(spans),windows=len(d["x"]),robots=robots))
        print(marker.read_text(),flush=True)
    finally:store.close()

def verified(root,task):
    p=read(root/"prepared.json")
    check(p["contract"]["dataset"]==f"trifinger-cube-{task}-real-expert-v0" and p["contract"]["code"]==code(),"Wrong source contract")
    for n,k in (("windows.npz","windows_sha"),("boundaries.json","boundary_sha")):check(digest(root/n)==p[k],"Changed "+n)
    check(digest(root/"publisher-dataset.yaml")==p["contract"]["publisher_manifest_sha"],"Publisher manifest changed")
    return p

def load(root,task):
    p=verified(root,task)
    with np.load(root/"windows.npz",allow_pickle=False) as z:d={k:z[k] for k in z.files}
    n=p["windows"];check(d["x"].shape==(n,180) and d["a"].shape==(n,576) and d["y"].shape==(n,2,3),"Wrong window shapes")
    check(all(np.isfinite(v).all() for v in d.values()),"Nonfinite source")
    b=read(root/"boundaries.json");sp={q["episode"]:q for q in b["spans"] if q["status"]=="included"}
    check(set(sp)==set(d["episode"]) and len(np.unique(np.column_stack((d["episode"],d["step"])),axis=0))==n,"Episode inventory mismatch")
    for e,q in sp.items():
        j=d["episode"]==e
        check(np.all(d["robot"][j]==q["robot"]),"Robot mismatch")
        np.testing.assert_array_equal(d["step"][j],window_steps(q["rows"],horizon=64,stride=80))
    return d

def split(src,target,r,scope):
    same=scope=="push_within";rs=sorted(map(int,np.unique(src["robot"])))
    v=rs[(rs.index(r)+1)%len(rs)] if r in rs else rs[0]
    d=src if same else {k:np.concatenate((src[k],target[k][target["robot"]==r])) for k in src}
    tr=np.flatnonzero((src["robot"]!=r)&(src["robot"]!=v))
    va=np.flatnonzero((src["robot"]==v)&(src["episode"]%2==0))
    ca=np.flatnonzero((src["robot"]==v)&(src["episode"]%2==1))
    te=np.flatnonzero(src["robot"]==r) if same else np.arange(len(src["x"]),len(d["x"]))
    check(min(map(len,(tr,va,ca,te)))>0,"Empty training/validation/calibration/test split")
    check(not set(d["robot"][tr])&{r,v} and v!=r,"Physical identity leakage")
    check(not set(d["episode"][va])&set(d["episode"][ca]),"Calibration episode leakage")
    return d,tr,va,ca,te,v

def weights(ep):
    _,j,n=np.unique(ep,return_inverse=True,return_counts=True)
    return 1/(len(n)*n[j])

def metrics(y,p,ep):
    e=np.linalg.norm(y-p,axis=1);m=np.linalg.norm(y,axis=1)
    check(np.isfinite(e).all(),"Nonfinite error")
    out=dict(mean_m=float(weights(ep)@e),p95_m=float(np.quantile(e.astype(np.float64),.95)),exceed_50mm=float(np.mean(e>.05)))
    for k,j in (("low",m<.005),("medium",(m>=.005)&(m<.02)),("high",m>=.02)):
        out[k]=float(e[j].mean(dtype=np.float64)) if j.any() else None
        out[k+"_n"]=int(j.sum())
    return out

def choose_gate(b,a,y,ep,g,n):
    """Enumerate fixed grid using only disjoint source calibration labels."""
    mag=np.linalg.norm(y,axis=1);lo=mag<.005;hi=mag>=.02
    if not lo.any() or not hi.any():return np.zeros(n),dict(reason="empty calibration motion stratum")
    w=weights(ep);score=np.zeros((n,len(GRID),3),np.float64)
    for i in range(n):
        j=g==i
        for k,t in enumerate(GRID):
            e=np.linalg.norm(b[j]+t*(a[j]-b[j])-y[j],axis=1)
            score[i,k]=[w[j]@e,e[lo[j]].sum(dtype=np.float64)/lo.sum(),e[hi[j]].sum(dtype=np.float64)/hi.sum()]
    base=score[:,0].sum(0);best=None
    for k in itertools.product(range(len(GRID)),repeat=n):
        risk=score[np.arange(n),k].sum(0)
        if risk[1]>base[1]+MARGIN+1e-12 or risk[2]>base[2]+1e-12:continue
        key=(float(risk[0]),float(risk[2]),float(risk[1]),sum(k),k)
        if best is None or key<best[0]:best=(key,k,risk)
    check(best is not None,"Blind fallback must be feasible")
    return GRID[list(best[1])],dict(baseline=base.tolist(),selected=best[2].tolist(),calibration_low=int(lo.sum()),calibration_high=int(hi.sum()))

def gate_inputs(d,x,a,tr,beta=None,thresholds=None):
    if beta is None:beta=regression(ones(x[tr]),a[tr],.01)
    past=np.linalg.norm(d["x"][:,129:132],axis=1)
    residual=np.linalg.norm(a-ones(x)@beta,axis=1)
    if thresholds is None:thresholds=np.array([np.median(past[tr]),np.median(residual[tr])])
    motion=(past>=thresholds[0]).astype(np.int64);support=(residual>=thresholds[1]).astype(np.int64)
    return beta,thresholds,{"global":(np.zeros(len(x),np.int64),1),"motion_only":(motion,2),"residual_only":(support,2),"local":(2*motion+support,4)}

def job(src,target,r,h,seed,scope,folder):
    d,tr,va,ca,te,v=split(src,target,r,scope); y=d["y"][:,HORIZONS.index(h)]
    x,xp=pca(d["x"],tr,24);a,ap=pca(d["a"][:,:9*h],tr,16)
    arr=dict(train=tr,validation=va,calibration=ca,test=te,actual=y[te],episode=d["episode"][te],step=d["step"][te],
             x_mean=xp[0],x_std=xp[1],x_pca=xp[2],a_mean=ap[0],a_std=ap[1],a_pca=ap[2])
    pred={};fits=[];gates={};test={"persistence":np.zeros_like(y[te]),"constant_velocity":h/8*d["x"][te,129:132]}
    for arm in ("blind","action"):
        f=features(x,a,seed,arm=="blind");best=None
        for lam in LAM:
            beta,it,conv=solve(f[tr],y[tr]/SCALE,lam,True)
            loss=float(weights(d["episode"][va])@np.linalg.norm((f[va]@beta)*SCALE-y[va],axis=1))
            fits.append(dict(arm=arm,lam=lam,validation_m=loss,iterations=it,converged=conv))
            if conv and (best is None or loss<best[0]):best=(loss,lam,beta)
        check(best is not None,"No converged candidate "+arm)
        loss,lam,beta=best;arr["beta_"+arm]=beta;arr["val_"+arm]=np.array([loss,lam])
        pred[arm]=(f@beta)*SCALE;test[arm]=pred[arm][te]
    rb,thresholds,groups=gate_inputs(d,x,a,tr)
    arr["residual_beta"]=rb;arr["thresholds"]=thresholds
    for arm,(g,n) in groups.items():
        alpha,log=choose_gate(pred["blind"][ca],pred["action"][ca],y[ca],d["episode"][ca],g[ca],n)
        arr["alpha_"+arm]=alpha;arr["group_"+arm]=g[te];gates[arm]=log
        test[arm]=pred["blind"][te]+alpha[g[te],None]*(pred["action"][te]-pred["blind"][te])
    report={}
    for arm in ARMS:
        arr["pred_"+arm]=test[arm];report[arm]=metrics(y[te],test[arm],d["episode"][te])
    save(folder/"predictions.npz",**arr);write(folder/"metrics.json",report);write(folder/"fitlog.json",dict(fits=fits,gates=gates))
    return dict(robot=r,validation_robot=v,horizon=h,seed=seed,training_robots=sorted(map(int,np.unique(d["robot"][tr]))),
                hashes={n:digest(folder/n) for n in ("predictions.npz","metrics.json","fitlog.json")})

def contract(lift,push):
    return dict(code=code(),lift=digest(lift/"prepared.json"),push=digest(push/"prepared.json"),
                scopes=list(SCOPES),horizons=list(HORIZONS),seeds=list(SEEDS),arms=list(ARMS),grid=GRID.tolist(),
                margin_m=MARGIN,primary="64-step lift_to_push local mean lower than blind and action, high lower than blind, low increase <= 0.5mm; descriptive")

def evaluate(lift,push,out,limit):
    l,p=load(lift,"lift"),load(push,"push")
    ep=lambda root:{q["episode_sha"] for q in read(root/"boundaries.json")["spans"] if q["status"]=="included"}
    check(not ep(lift)&ep(push),"Exact recorded episode overlap")
    c=contract(lift,push);cp=out/"contract.json"
    if cp.exists():check(read(cp)==c,"Changed V12 contract")
    else:write(cp,c)
    rows=[];done=0
    for scope in SCOPES:
        src=p if scope=="push_within" else l
        for r in sorted(map(int,np.unique(p["robot"]))):
            for h in HORIZONS:
                for seed in SEEDS:
                    folder=out/scope/f"robot-{r}"/f"h{h}-s{seed}";mark=folder/"complete.json"
                    if mark.exists():
                        q=read(mark);check(q["contract_sha"]==digest(cp) and all(digest(folder/n)==v for n,v in q["hashes"].items()),"Changed job")
                    else:
                        if done>=limit:return
                        q=job(src,p,r,h,seed,scope,folder);q["contract_sha"]=digest(cp);write(mark,q);done+=1
                        print("Completed",scope,r,h,seed,flush=True)
                    rows.append(dict(scope=scope,robot=r,horizon=h,seed=seed,metrics=read(folder/"metrics.json")))
    write(out/"summary.json",rows);write(out/"complete.json",dict(contract_sha=digest(cp),summary_sha=digest(out/"summary.json"),jobs=len(rows)))

def main():
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=("prepare","evaluate"),required=True)
    p.add_argument("--task",choices=TASKS)
    for k in ("source","lift","push","out"):p.add_argument("--"+k,type=Path,required=k=="out")
    p.add_argument("--limit",type=int,default=3);a=p.parse_args()
    if a.stage=="prepare":
        if a.task is None or a.source is None:p.error("--task and --source required")
        prepare(a.task,a.source,a.out)
    else:
        if a.lift is None or a.push is None or a.limit<1:p.error("require --lift, --push, positive --limit")
        evaluate(a.lift,a.push,a.out,a.limit)
if __name__=="__main__":main()
