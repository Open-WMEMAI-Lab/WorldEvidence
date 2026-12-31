"""Predictive-value acquisition on TriFinger Lift, using Push for development."""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from .real_v9 import (UPSTREAM, SEEDS, download, digest, write, save, pca,
                      regression, ones, scores)
from .trifinger_episodes import episode_bounds, window_steps

NAME = "trifinger-cube-lift-real-mixed-v0"
BASE = "https://robots.real-robot-challenge.com/public/trifinger_rl_datasets/" + NAME + ".zarr/"
ARMS = ("random", "context", "marginal", "conditional", "gain", "full", "blind")
LAM = (.01, .1)
SCALE = .05
EPS = .01  # 0.5 mm in displacement units


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(p):
    return json.loads(p.read_text())


def original(root):
    import yaml
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "dataset.yaml"
    download(BASE + "dataset.yaml", manifest)
    m = yaml.safe_load(manifest.read_text())
    hashes, expected = m["md5_hash_parts"], m["md5_hash_complete"]
    check(len(hashes) == m["n_parts"] and len(hashes) > 0 and len(expected) == 32,
          "Invalid publisher manifest")
    p = root / "data.mdb"
    if p.is_file() and digest(p, "md5") == expected:
        return p, manifest
    temp = root / "data.tmp"
    with temp.open("wb") as dst:
        for i, h in enumerate(hashes):
            part = root / f"part_{i:03d}"
            download(BASE + part.name, part, h)
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, 4 * 1024**2)
            print("Verified publisher part", i + 1, "/", len(hashes), flush=True)
    check(digest(temp, "md5") == expected, "Publisher reconstructed MD5 mismatch")
    os.replace(temp, p)
    for i in range(len(hashes)):
        (root / f"part_{i:03d}").unlink(missing_ok=True)
    return p, manifest


def prepare(root, out):
    import zarr
    p, manifest = original(root)
    contract = dict(dataset=NAME, upstream=UPSTREAM, url=BASE, source_sha=digest(p),
                    publisher_manifest_sha=digest(manifest), code_sha=digest(Path(__file__)),
                    history=8, horizon=16, stride=24, obs_dim=139, action_dim=9,
                    layout="same 90 sensor/action channels as Push, goals and robot ID omitted")
    receipt = out / "prepared.json"
    if receipt.exists():
        c = read(receipt)
        check(c["contract"] == contract and digest(out/"windows.npz") == c["windows_sha"]
              and digest(out/"boundaries.json") == c["boundary_sha"], "Changed Lift contract")
        return
    store = zarr.LMDBStore(str(root), readonly=True, lock=False)
    try:
        db = zarr.open_group(store=store, mode="r")
        obs, act = db["observations"], db["actions"]
        n = len(obs)
        check(obs.shape == (n,139) and act.shape == (n,9),
              f"Unexpected Lift schema: {obs.shape}, {act.shape}")
        ends0 = db["episode_ends"][:] if "episode_ends" in db else None
        starts, ends, audit = episode_bounds(db["timeouts"][:], n, ends0)
        check(audit["unmarked_tail_rows"] <= .05*n, "Excess unmarked tail")
        fields = {k:[] for k in ("x","a","y","episode","robot","step")}
        spans = []
        for i,(lo,hi) in enumerate(zip(starts,ends)):
            s = np.asarray(obs[int(lo):int(hi)+1], dtype=np.float32)
            a = np.asarray(act[int(lo):int(hi)+1], dtype=np.float32)
            t = window_steps(len(s))
            span = dict(episode=i,start=int(lo),end=int(hi),rows=len(s),windows=len(t))
            spans.append(span)
            if not np.isfinite(s).all() or not np.isfinite(a).all() or len(t)<8:
                span.update(status="excluded",reason="nonfinite or fewer than eight windows")
                continue
            ids = s[:,120]
            check(np.all(ids==ids[0]) and 1<=ids[0]<=20 and ids[0]==round(float(ids[0])),
                  f"Inconsistent physical robot ID in Lift episode {i}")
            np.testing.assert_allclose(s[:,:24],s[:,35:59],atol=1e-5,rtol=0)
            check(np.allclose(s[:,66:90],s[0,66:90],atol=1e-6,rtol=0),f"Goal changes within episode {i}")
            q = np.column_stack((s[:,24:66],s[:,90:120],s[:,121:]))
            check(q.shape[1]==90, "Wrong common physical feature layout")
            x = np.column_stack((q[t],q[t]-q[t-8]))
            values = (x,a[t[:,None]+np.arange(16)].reshape(len(t),144),
                      s[t+16,63:66]-s[t,63:66],np.full(len(t),i),
                      np.full(len(t),int(ids[0])),t)
            for k,v in zip(fields,values): fields[k].append(v)
            span.update(status="included",robot=int(ids[0]))
            if (i+1)%256==0: print("Lift episodes inspected",i+1,"/",len(ends),flush=True)
        check(sum(s["status"]=="excluded" for s in spans)<=.05*len(spans), "Excess excluded episodes")
        d = {k:np.concatenate(v) for k,v in fields.items()}
        check(len(np.unique(d["robot"]))>=3,"Need three physical robots")
        save(out/"windows.npz",**d)
        write(out/"boundaries.json",dict(audit=audit,spans=spans))
        shutil.copy2(manifest,out/"publisher-dataset.yaml")
        write(receipt,dict(contract=contract,windows_sha=digest(out/"windows.npz"),
                           boundary_sha=digest(out/"boundaries.json"),transitions=n,
                           episodes=len(spans),windows=len(d["x"]),robots=sorted(map(int,np.unique(d["robot"])))))
        print(receipt.read_text(),flush=True)
    finally:
        store.close()


def dataset(root, push=False):
    c=read(root/"prepared.json")
    check(digest(root/"windows.npz")==c["windows_sha"],"Window bytes changed")
    with np.load(root/"windows.npz",allow_pickle=False) as z:
        d={k:z[k] for k in ("x","a","y","episode","robot","step")}
    if push:
        check(c["contract"]["dataset"]=="trifinger-cube-push-real-mixed-v0","Wrong Push source")
        cols=np.r_[np.arange(42),np.arange(45,93)]
        d["x"]=d["x"][:,np.r_[cols,93+cols]]
        d["y"]=d["y"][:,-1]
    else:
        check(c["contract"]["dataset"]==NAME and digest(root/"boundaries.json")==c["boundary_sha"],"Wrong Lift source")
    check(d["x"].shape[1]==180 and d["a"].shape[1]==144 and d["y"].shape[1]==3,"Wrong common window layout")
    return d


def features(x,a,seed,blind=False):
    z=np.column_stack((x,np.zeros_like(a) if blind else a)).astype(np.float32)
    rng=np.random.default_rng(seed)
    w=rng.normal(0,1/np.sqrt(z.shape[1]),(z.shape[1],48)).astype(np.float32)
    b=rng.uniform(0,2*np.pi,48).astype(np.float32)
    return ones(np.column_stack((z,np.cos(z@w+b))))


def choose(tr,ep,sc,f,y,seed):
    # Exactly four shared, random initial labels and four additional labels per episode.
    rng=np.random.default_rng(seed)
    groups=np.split(np.arange(len(tr)),np.flatnonzero(np.diff(ep[tr]))+1)
    check(all(len(g)>=8 for g in groups),"Insufficient eligible windows")
    groups=[rng.permutation(g) for g in groups]
    init=np.concatenate([tr[g[:4]] for g in groups])
    gain=np.empty(len(init),np.float32)
    for parity in (0,1):
        v=ep[init]%2==parity
        check(v.any() and (~v).any(),"Empty cross-fit partition")
        beta=regression(f[init[~v]],y[init[~v]],.01)
        e0=np.linalg.norm(y[init[v]],axis=1)
        e1=np.linalg.norm(y[init[v]]-f[init[v]]@beta,axis=1)
        gain[v]=(e0-e1)/(e0+e1+EPS)
    # Gain labels depend only on the shared initial label budget, never on unselected targets.
    gb=regression(f[init],gain[:,None],.01)
    sc={**sc,"gain":(f[tr]@gb).ravel()}
    chosen={}
    for name in ARMS[:5]:
        extra=[]
        for g in groups:
            j=g[4:]
            if name!="random": j=j[np.argsort(-sc[name][j],kind="stable")]
            extra.extend(tr[j[:4]])
        ids=np.sort(np.r_[init,extra])
        check(len(np.unique(ids))==8*len(groups),"Unmatched label budget")
        chosen[name]=ids
    return {**chosen,"full":tr,"blind":tr},init,gb


def solve(f,y,lam,robust):
    f=np.asarray(f,dtype=np.float64); y=np.asarray(y,dtype=np.float64)
    beta=regression(f,y,lam).astype(np.float64)
    reg=np.eye(f.shape[1])*lam; reg[0,0]=0
    def objective(b):
        e=np.sum((f@b-y)**2,axis=1)
        return float(np.sqrt(e+EPS**2).mean()+.5*lam*np.square(b[1:]).sum())
    if not robust: return beta.astype(np.float32),0,True
    old=objective(beta)
    for i in range(40):
        w=1/np.sqrt(np.sum((f@beta-y)**2,axis=1)+EPS**2)
        b=np.linalg.solve((f.T*w)@f/len(f)+reg,(f.T*w)@y/len(f))
        value=objective(b)
        check(value<=old+1e-9,"Robust MM objective increased")
        if old-value<=1e-6*max(1.,old): return b.astype(np.float32),i+1,True
        old,beta=value,b
    return beta.astype(np.float32),40,False


def fold(train,test,r,v,out):
    same=train is test
    if same:
        d=train
        tr=np.flatnonzero((d["robot"]!=r)&(d["robot"]!=v)); va=np.flatnonzero(d["robot"]==v); te=np.flatnonzero(d["robot"]==r)
    else:
        d={k:np.concatenate((train[k],test[k][test["robot"]==r])) for k in train}
        n=len(train["x"]); tr=np.flatnonzero((train["robot"]!=r)&(train["robot"]!=v)); va=np.flatnonzero(train["robot"]==v); te=np.arange(n,len(d["x"]))
    check(min(len(tr),len(va),len(te))>0,"Empty physical robot split")
    check(not set(d["robot"][tr])&{r,v},"Robot leakage")
    x,xp=pca(d["x"],tr,24); a,ap=pca(d["a"],tr,16)
    sc=scores(x,a,tr,d["episode"]); y=d["y"]/SCALE
    ep=d["episode"]; eids=np.unique(ep[te]); arrays=dict(test=te,train=tr,validation=va,episode=ep[te],
        step=d["step"][te],actual=d["y"][te],x_mean=xp[0],x_std=xp[1],x_pca=xp[2],a_mean=ap[0],a_std=ap[1],a_pca=ap[2])
    records=[]; fitlog=[]; motion=np.linalg.norm(d["y"][te],axis=1)
    def record(name,seed,pred):
        err=np.linalg.norm(pred-d["y"][te],axis=1)
        check(np.isfinite(err).all(),"Nonfinite predictions")
        arrays[f"pred_{name}_{seed}"]=pred
        for e in eids:
            j=ep[te]==e
            records.append(dict(method=name,seed=seed,episode=int(e),error_m=float(err[j].mean())))
        for label,j in (("under_5mm",motion<.005),("5_to_20mm",(motion>=.005)&(motion<.02)),("at_least_20mm",motion>=.02)):
            fitlog.append(dict(method=name,seed=seed,bin=label,count=int(j.sum()),error_m=float(err[j].mean()) if j.any() else None))
    record("persistence",0,np.zeros_like(d["y"][te]))
    record("constant_velocity",0,2*d["x"][te,129:132])
    for seed in SEEDS:
        f=features(x,a,seed); selected,initial,gb=choose(tr,ep,sc,f,y,seed)
        arrays[f"initial_{seed}"]=initial; arrays[f"gain_beta_{seed}"]=gb
        for name in ARMS:
            g=features(x,a,seed,True) if name=="blind" else f
            ids=selected[name]; arrays[f"ids_{name}_{seed}"]=ids
            for kind in ("ridge","robust"):
                best=None
                for lam in LAM:
                    beta,it,conv=solve(g[ids],y[ids],lam,kind=="robust")
                    loss=float(np.linalg.norm(g[va]@beta-y[va],axis=1).mean())
                    fitlog.append(dict(method=name+"_"+kind,seed=seed,lambda_=lam,val_scaled=loss,iterations=it,converged=conv))
                    if best is None or loss<best[0]: best=(loss,lam,beta)
                loss,lam,beta=best; method=name+"_"+kind
                arrays[f"beta_{method}_{seed}"]=beta; arrays[f"val_{method}_{seed}"]=np.array([loss,lam])
                record(method,seed,(g[te]@beta)*SCALE)
                print("robot",r,method,seed,"labels",len(ids),"validation mm",round(loss*SCALE*1000,4),flush=True)
    save(out/"predictions.npz",**arrays); write(out/"records.json",records); write(out/"fitlog.json",fitlog)
    means={m:float(np.mean([q["error_m"] for q in records if q["method"]==m])) for m in sorted({q["method"] for q in records})}
    return dict(robot=r,validation_robot=v,training_robots=sorted(map(int,np.unique(d["robot"][tr]))),
                test_windows=len(te),test_episodes=len(eids),means_m=means,
                hashes={n:digest(out/n) for n in ("predictions.npz","records.json","fitlog.json")})


def evaluate(push,lift,out,limit,development=False):
    p=dataset(push,True); l=p if development else dataset(lift)
    robots=sorted(map(int,np.unique(l["robot"])))
    scopes=("push_development",) if development else ("lift_within","push_to_lift")
    contract=dict(code_sha=digest(Path(__file__)),push_sha=digest(push/"prepared.json"),
        lift_sha=None if development else digest(lift/"prepared.json"),scopes=list(scopes),seeds=list(SEEDS),
        methods=list(ARMS),lambda_=list(LAM),initial_labels=4,additional_labels=4,
        target_scale=SCALE,epsilon=EPS,primary="gain_robust minus random_robust and conditional_robust on fresh Lift; descriptive robot-macro; all methods reported")
    cp=out/"contract.json"
    if cp.exists(): check(read(cp)==contract,"V10 contract changed")
    else: write(cp,contract)
    summary={}; done=0
    for scope in scopes:
        train=p if scope=="push_to_lift" else l
        trrobots=sorted(map(int,np.unique(train["robot"])))
        summary[scope]={}
        for r in robots:
            v=trrobots[(trrobots.index(r)+1)%len(trrobots)] if r in trrobots else trrobots[0]
            root=out/scope/f"robot-{r}"; mark=root/"complete.json"
            if mark.exists():
                m=read(mark); check(m["contract_sha"]==digest(cp) and all(digest(root/n)==h for n,h in m["hashes"].items()),"Corrupt V10 fold")
            else:
                if done>=limit: return
                m=fold(train,l,r,v,root); m["contract_sha"]=digest(cp); write(mark,m); done+=1
            summary[scope][str(r)]=m["means_m"]
    macro={s:{m:float(np.mean([v[m] for v in rs.values()])) for m in next(iter(rs.values()))} for s,rs in summary.items()}
    write(out/"summary.json",dict(per_robot_m=summary,macro_m=macro,
          limitations="Factual state/torque forecasts, not interventions, safety or hardware deployment. Push development already observed; Lift unseen until this run."))
    write(out/"complete.json",dict(contract_sha=digest(cp),summary_sha=digest(out/"summary.json")))
    print((out/"summary.json").read_text(),flush=True)


def main():
    a=argparse.ArgumentParser(); a.add_argument("--stage",choices=("prepare","evaluate","development"),required=True)
    a.add_argument("--source",type=Path); a.add_argument("--push",type=Path); a.add_argument("--lift",type=Path)
    a.add_argument("--out",type=Path,required=True); a.add_argument("--limit",type=int,default=1); p=a.parse_args()
    if p.stage=="prepare":
        if p.source is None: a.error("--source required")
        prepare(p.source,p.out)
    else:
        if p.push is None or (p.stage=="evaluate" and p.lift is None) or p.limit<1: a.error("--push, --lift for evaluate, and positive limit required")
        evaluate(p.push,p.lift,p.out,p.limit,p.stage=="development")


if __name__=="__main__":
    main()
