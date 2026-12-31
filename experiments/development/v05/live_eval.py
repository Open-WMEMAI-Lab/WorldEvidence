"""Independent recorded-data checks and matched live information-channel evaluation."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .oracle import evaluate
from .empirical import ci
from .restore_v3 import sha

MODES=("initial","post","history")
GRID=(4,16,32)
def read(root,m,split):
    start,n,_=m["design"][split];rows=[]
    for seed in range(start,start+n):
        p=root/split/f"{seed}.npz"
        if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]:raise RuntimeError("Shard hash")
        with np.load(p,allow_pickle=False) as d:
            q,raw,a=d["q"],d["raw"],d["a"];W,A,P,H,G=4,len(m["arms"]),len(m["plans"]),m["horizon"],len(m["offsets"])
            assert q.shape==raw.shape==(W,A,P,H+1,6) and a.shape==(W,A,P,H,4)
            assert np.isfinite(raw).all() and np.isfinite(a).all() and np.abs(a).max()<=1
            np.testing.assert_array_equal(q,np.rint(raw/.002).astype(np.int32))
            assert np.all(q[:,:,:,0]==q[0,0,0,0])
            np.testing.assert_array_equal(d["params"],m["worlds"][split])
            dt=np.diff(d["time"],axis=-1);assert np.all(dt>0)
            np.testing.assert_allclose(dt,np.full_like(dt,dt.flat[0]),atol=1e-9,rtol=0)
            for w in range(W):
                f=d["friction"][w];f=f[np.isfinite(f)];assert len(f)
                np.testing.assert_allclose(f,d["params"][w,1],atol=1e-6)
            k=m["probe_budget"]
            np.testing.assert_array_equal(q[:,1:,:,:k+1],np.broadcast_to(q[:,1:,:1,:k+1],q[:,1:,:,:k+1].shape))
            np.testing.assert_array_equal(a[:,1:,:,:k],np.broadcast_to(a[:,1:,:1,:k],a[:,1:,:,:k].shape))
            goals=q[0,0,0,0,3:5]*.002+np.asarray(m["offsets"])
            np.testing.assert_allclose(goals,d["goals"],atol=1e-12)
            xyz=raw[:,:,:,-1,3:6];ok=(d["table"][:,:,:,-1]>0)&np.all(np.abs(xyz[...,:2]-d["table_center"][:2])<=d["table_size"][:2],axis=-1)
            dist=np.linalg.norm(xyz[:,:,:,None,:2]-goals,axis=-1)
            u=np.maximum(0,1-dist/.20)*ok[...,None];s=((dist<=.03)&ok[...,None]).astype(float)
            np.testing.assert_allclose(u,d["utility"],atol=1e-12,rtol=0);np.testing.assert_array_equal(s,d["success"])
            prefix=q[:,:,0,:k+1].copy();prefix[:,0,1:]=prefix[:,0,:1] # direct decisions have only t=0 available
            motion=np.linalg.norm(raw[:,:,0,k,3:6]-raw[:,:,0,0,3:6],axis=-1)
            rows.append((prefix,u,s,motion))
    return tuple(np.stack(v) for v in zip(*rows))
def features(d,arm,mode):
    q=d[0][:,:,arm].astype(float)*.002;initial=q[:,:,0]
    x=[initial.reshape(-1,6)/(.15*np.sqrt(6))]
    if arm and mode in ("post","history"):x.append((q[:,:,-1]-initial).reshape(-1,6)/(.10*np.sqrt(6)))
    if arm and mode=="history":x.append((q[:,:,1:]-initial[:,:,None]).reshape(len(x[0]),-1)/(.10*np.sqrt(6*(q.shape[2]-1))))
    return np.concatenate(x,axis=1)
def predict(train,test,arm,mode,n):
    x,y=features(train,arm,mode),features(test,arm,mode)
    dist=np.maximum((y*y).sum(1)[:,None]+(x*x).sum(1)[None]-2*y@x.T,0)
    cut=np.partition(dist,n-1,axis=1)[:,n-1,None];w=(dist<=cut+1e-12).astype(float);w/=w.sum(1,keepdims=True)
    u=train[1][:,:,arm];return (w@u.reshape(len(x),-1)).reshape(len(y),*u.shape[-2:]).argmax(1)
def actual(d,arm,choice):
    u,s=d[1:3];C,W=u.shape[:2];G=u.shape[-1];idx=(np.arange(C)[:,None,None],np.arange(W)[None,:,None],arm,choice.reshape(C,W,G),np.arange(G)[None,None,:])
    return np.stack((u[idx].mean((1,2)),s[idx].mean((1,2))),axis=-1)
def oracle(d,arm,mode):
    q,u,s=d[:3];r=[]
    for c in range(len(q)):
        h=q[c,:,arm]
        if mode=="initial" or arm==0:h=h[:,:1]
        elif mode=="post":h=h[:,[0,-1]]
        v=evaluate(h,np.zeros((len(h),len(h[0])-1,1)),u[c,:,arm],len(h[0])-1)
        r.append((v["privileged"].mean(),v["bayes"].mean()))
    return np.asarray(r)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    root,out=a.data,a.out;out.mkdir(parents=True,exist_ok=True);m=json.loads((root/"manifest.json").read_text())
    done=json.loads((root/"complete.json").read_text())
    if m["protocol"]!="live-push-v5" or done["manifest_sha"]!=sha(root/"manifest.json") or done["contexts"]!=sum(v[1] for v in m["design"].values()):raise RuntimeError("Incomplete live data")
    train,val=read(root,m,"train"),read(root,m,"validation")
    settings={}
    for arm in range(len(m["arms"])):
        for mode in MODES:
            scores={n:float(actual(val,arm,predict(train,val,arm,mode,n))[:,0].mean()) for n in GRID}
            settings[arm,mode]=max(GRID,key=lambda n:scores[n])
    (out/"settings.json").write_text(json.dumps({f"{a}/{b}":n for (a,b),n in settings.items()},indent=2))
    records=[];summary={}
    for split,(start,n,_) in m["design"].items():
        if split in ("train","validation"):continue
        d=read(root,m,split);v={};o={};report={}
        for arm,name in enumerate(m["arms"]):
            for mode in MODES:
                v[arm,mode]=actual(d,arm,predict(train,d,arm,mode,settings[arm,mode]))
                o[arm,mode]=oracle(d,arm,mode)
                report[f"{name}/{mode}"]={"utility":ci(v[arm,mode][:,0]),"success":ci(v[arm,mode][:,1]),"oracle":ci(o[arm,mode][:,1]),"privileged":ci(o[arm,mode][:,0])}
                for i,(learned,bound) in enumerate(zip(v[arm,mode],o[arm,mode])):
                    records.append(dict(split=split,context=start+i,arm=name,mode=mode,utility=float(learned[0]),success=float(learned[1]),privileged=float(bound[0]),bayes=float(bound[1])))
            if np.any(o[arm,"history"][:,1]+1e-12<o[arm,"post"][:,1]) or np.any(o[arm,"post"][:,1]+1e-12<o[arm,"initial"][:,1]):raise RuntimeError("Information refinement failed")
            report[name+"/uniform_random"]={"utility":ci(d[1][:,:,arm].mean((1,2,3))),"success":ci(d[2][:,:,arm].mean((1,2,3)))}
        for arm,name in enumerate(m["arms"][1:],1):
            report[name+"/information_gain"]=ci(o[arm,"history"][:,1]-o[arm,"initial"][:,1])
            report[name+"/history_beyond_post"]=ci(o[arm,"history"][:,1]-o[arm,"post"][:,1])
            report[name+"/changed_dynamics_vs_idle"]=ci(o[arm,"initial"][:,1]-o[1,"initial"][:,1])
            report[name+"/net_oracle_vs_idle"]=ci(o[arm,"history"][:,1]-o[1,"history"][:,1])
            report[name+"/net_learned_vs_direct"]=ci(v[arm,"history"][:,0]-v[0,"initial"][:,0])
            report[name+"/probe_motion_m"]=ci(d[3][:,:,arm].mean(1))
        summary[split]=report;print(split,json.dumps(report),flush=True)
    with (out/"records.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/"complete.json").write_text(json.dumps(dict(status="live_v5_recorded_data_and_empirical_evaluation_complete",data_manifest_sha=done["manifest_sha"],contexts=done["contexts"],records=len(records),note="No learned JEPA or hardware results. Oracle knows finite candidate worlds."),indent=2))
if __name__=="__main__":main()
