"""Motion-coverage data selection on TriFinger Lift recordings."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from .real_v9 import UPSTREAM, SEEDS, download, digest, write, save, pca, scores
from .real_v10 import features, solve, SCALE
from .trifinger_episodes import episode_bounds, window_steps

COHORTS = ("weak-n-expert", "smooth-expert")
HORIZONS = (16, 64)
STRIDE = 80
LAM = (.01, .1)
ARMS = ("random", "motion_top", "conditional", "balanced_random", "balanced_conditional", "full", "balanced_blind")
SCOPES = ("smooth_within", "weak_to_smooth")


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read(p):
    return json.loads(p.read_text())


def contract_code():
    return {n: digest(Path(__file__).with_name(n)) for n in
            ("real_v11.py", "real_v10.py", "real_v9.py", "trifinger_episodes.py")}


def prepare(cohort, root, out):
    import yaml
    import zarr
    name = "trifinger-cube-lift-real-" + cohort + "-v0"
    base = "https://robots.real-robot-challenge.com/public/trifinger_rl_datasets/" + name + ".zarr/"
    root.mkdir(parents=True, exist_ok=True)
    manifest = root/"dataset.yaml"
    download(base+"dataset.yaml", manifest)
    m = yaml.safe_load(manifest.read_text())
    hashes, md5 = m["md5_hash_parts"], m["md5_hash_complete"]
    check(len(hashes)==m["n_parts"] and len(hashes)>0 and len(md5)==32, "Invalid publisher manifest")
    raw = root/"data.mdb"
    if not raw.exists() or digest(raw, "md5") != md5:
        tmp = root/"data.tmp"
        with tmp.open("wb") as dst:
            for i,h in enumerate(hashes):
                part = root/f"part_{i:03d}"
                download(base+part.name, part, h)
                with part.open("rb") as src:
                    shutil.copyfileobj(src,dst,4*1024**2)
                print("Verified publisher part",i+1,"/",len(hashes),flush=True)
        check(digest(tmp,"md5")==md5,"Original publisher MD5 mismatch")
        os.replace(tmp,raw)
        for i in range(len(hashes)):
            (root/f"part_{i:03d}").unlink(missing_ok=True)
    contract=dict(dataset=name,url=base,upstream=UPSTREAM,source_sha=digest(raw),
                  publisher_manifest_sha=digest(manifest),code=contract_code(),
                  history=8,horizons=list(HORIZONS),stride=STRIDE)
    marker=out/"prepared.json"
    if marker.exists():
        verify_data(out,cohort)
        check(read(marker)["contract"]==contract,"Prepared contract changed")
        return
    store=zarr.LMDBStore(str(root),readonly=True,lock=False)
    try:
        db=zarr.open_group(store=store,mode="r")
        obs,act=db["observations"],db["actions"];n=len(obs)
        check(obs.shape==(n,139) and act.shape==(n,9),f"Unexpected original shape {obs.shape}, {act.shape}")
        starts,ends,audit=episode_bounds(db["timeouts"][:],n,db["episode_ends"][:] if "episode_ends" in db else None)
        check(audit["unmarked_tail_rows"]<=.05*n,"Excess unmarked tail")
        fields={k:[] for k in ("x","a","y","episode","robot","step")}
        spans=[]
        for e,(lo,hi) in enumerate(zip(starts,ends)):
            s=np.asarray(obs[int(lo):int(hi)+1],dtype=np.float32)
            a=np.asarray(act[int(lo):int(hi)+1],dtype=np.float32)
            t=window_steps(len(s),horizon=max(HORIZONS),stride=STRIDE)
            span=dict(episode=e,start=int(lo),end=int(hi),rows=len(s),windows=len(t))
            spans.append(span)
            if not np.isfinite(s).all() or not np.isfinite(a).all() or len(t)<8:
                span.update(status="excluded",reason="nonfinite or insufficient windows")
                continue
            ids=s[:,120];r=int(ids[0])
            check(1<=r<=20 and np.all(ids==r),"Invalid physical robot identity")
            np.testing.assert_allclose(s[:,:24],s[:,35:59],atol=1e-5,rtol=0)
            check(np.allclose(s[:,66:90],s[0,66:90],atol=1e-6,rtol=0),"Desired goal changed inside episode")
            q=np.column_stack((s[:,24:66],s[:,90:120],s[:,121:]))
            check(q.shape[1]==90,"Wrong physical feature layout")
            x=np.column_stack((q[t],q[t]-q[t-8]))
            y=np.stack([s[t+h,63:66]-s[t,63:66] for h in HORIZONS],axis=1)
            vals=(x,a[t[:,None]+np.arange(max(HORIZONS))].reshape(len(t),-1),y,
                  np.full(len(t),e),np.full(len(t),r),t)
            for k,v in zip(fields,vals): fields[k].append(v)
            h=hashlib.sha256()
            h.update(s.tobytes());h.update(a.tobytes())
            span.update(status="included",robot=r,episode_sha=h.hexdigest())
            if (e+1)%256==0: print(cohort,"episodes",e+1,"/",len(ends),flush=True)
        check(sum(v["status"]=="excluded" for v in spans)<=.05*len(spans),"Excess excluded episodes")
        d={k:np.concatenate(v) for k,v in fields.items()}
        robots=sorted(map(int,np.unique(d["robot"])))
        check(len(robots)>=3,"At least three robot identities required")
        out.mkdir(parents=True,exist_ok=True)
        save(out/"windows.npz",**d)
        write(out/"boundaries.json",dict(audit=audit,spans=spans))
        shutil.copy2(manifest,out/"publisher-dataset.yaml")
        write(marker,dict(contract=contract,windows_sha=digest(out/"windows.npz"),
                          boundary_sha=digest(out/"boundaries.json"),transitions=n,episodes=len(spans),
                          windows=len(d["x"]),robots=robots))
        print(marker.read_text(),flush=True)
    finally:
        store.close()


def verify_data(root, cohort):
    p=read(root/"prepared.json")
    check(p["contract"]["dataset"]=="trifinger-cube-lift-real-"+cohort+"-v0","Wrong cohort")
    check(p["contract"]["code"]==contract_code(),"Prepared code changed")
    for n,k in (("windows.npz","windows_sha"),("boundaries.json","boundary_sha")):
        check(digest(root/n)==p[k],"Prepared file changed: "+n)
    check(digest(root/"publisher-dataset.yaml")==p["contract"]["publisher_manifest_sha"],"Publisher manifest changed")
    return p


def load_data(root,cohort):
    p=verify_data(root,cohort)
    with np.load(root/"windows.npz",allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    n=p["windows"]
    check(d["x"].shape==(n,180) and d["a"].shape==(n,576) and d["y"].shape==(n,2,3),"Wrong prepared dimensions")
    check(all(np.isfinite(v).all() for v in d.values()),"Nonfinite prepared data")
    return d


def select(tr,ep,motion,conditional,seed):
    """Equal budget: exactly 2 from each observed-history rank quartile."""
    rng=np.random.default_rng(seed)
    check(np.all(np.diff(ep[tr])>=0),"Noncontiguous training episodes")
    groups=np.split(np.arange(len(tr)),np.flatnonzero(np.diff(ep[tr]))+1)
    chosen={k:[] for k in ARMS[:5]}
    for g in groups:
        check(len(g)>=8,"Insufficient training episode windows")
        g=rng.permutation(g)
        ranked=g[np.argsort(motion[g],kind="stable")]
        chosen["random"].extend(g[:8])
        chosen["motion_top"].extend(ranked[-8:])
        chosen["conditional"].extend(g[np.argsort(-conditional[g],kind="stable")][:8])
        for block in np.array_split(ranked,4):
            shuffled=rng.permutation(block)
            chosen["balanced_random"].extend(shuffled[:2])
            chosen["balanced_conditional"].extend(shuffled[np.argsort(-conditional[shuffled],kind="stable")][:2])
    result={k:np.sort(tr[v]) for k,v in chosen.items()}
    check(all(len(v)==8*len(groups) and len(np.unique(v))==len(v) for v in result.values()),"Budget mismatch")
    return {**result,"full":tr,"balanced_blind":result["balanced_conditional"]}


def make_fold(source,target,r,v,h,seed,scope,folder):
    same=scope=="smooth_within"
    d=source if same else {k:np.concatenate((source[k],target[k][target["robot"]==r])) for k in source}
    tr=np.flatnonzero((source["robot"]!=r)&(source["robot"]!=v))
    va=np.flatnonzero(source["robot"]==v)
    te=np.flatnonzero(source["robot"]==r) if same else np.arange(len(source["x"]),len(d["x"]))
    check(min(len(tr),len(va),len(te))>0,"Empty split")
    check(not set(d["robot"][tr])&{r,v},"Robot leakage")
    x,xp=pca(d["x"],tr,24);a,ap=pca(d["a"][:,:9*h],tr,16)
    past=np.linalg.norm(d["x"][tr,129:132],axis=1)
    cond=scores(x,a,tr,d["episode"])["conditional"]
    ids=select(tr,d["episode"],past,cond,seed)
    y=d["y"][:,HORIZONS.index(h)];ys=y/SCALE
    ep=d["episode"][te]; actual=y[te]
    arrays=dict(train=tr,validation=va,test=te,episode=ep,step=d["step"][te],actual=actual,
                x_mean=xp[0],x_std=xp[1],x_pca=xp[2],a_mean=ap[0],a_std=ap[1],a_pca=ap[2])
    log=[]; metrics={}
    def record(name,pred):
        check(np.isfinite(pred).all(),"Nonfinite prediction")
        arrays["pred_"+name]=pred
        err=np.linalg.norm(pred-actual,axis=1);mag=np.linalg.norm(actual,axis=1)
        per=[float(err[ep==e].mean()) for e in np.unique(ep)]
        bins={"low":mag<.005,"medium":(mag>=.005)&(mag<.02),"high":mag>=.02}
        metrics[name]=dict(episode_mean_m=float(np.mean(per)),p95_m=float(np.quantile(err,.95)),
                           exceed_50mm=float(np.mean(err>.05)),
                           strata={k:dict(n=int(j.sum()),error_m=float(err[j].mean()) if j.any() else None) for k,j in bins.items()})
    record("persistence",np.zeros_like(actual))
    record("constant_velocity",h/8*d["x"][te,129:132])
    f=features(x,a,seed)
    for arm in (*ARMS,"random_ridge"):
        k="random" if arm=="random_ridge" else arm
        g=features(x,a,seed,True) if arm=="balanced_blind" else f
        idx=ids[k];arrays["ids_"+arm]=idx
        best=None
        for lam in LAM:
            beta,it,conv=solve(g[idx],ys[idx],lam,arm!="random_ridge")
            err=float(np.linalg.norm(g[va]@beta-ys[va],axis=1).mean())
            log.append(dict(arm=arm,lambda_=lam,val_scaled=err,iterations=it,converged=conv))
            if conv and (best is None or err<best[0]):best=(err,lam,beta)
        check(best is not None,"No converged fit: "+arm)
        loss,lam,beta=best
        arrays["beta_"+arm]=beta;arrays["val_"+arm]=np.array([loss,lam])
        record(arm,(g[te]@beta)*SCALE)
    save(folder/"predictions.npz",**arrays);write(folder/"metrics.json",metrics);write(folder/"fits.json",log)
    return dict(test_robot=r,validation_robot=v,training_robots=sorted(map(int,np.unique(source["robot"][tr]))),
                horizon=h,seed=seed,hashes={n:digest(folder/n) for n in ("predictions.npz","metrics.json","fits.json")})


def evaluate(weak,smooth,out,limit):
    wp,sp=verify_data(weak,COHORTS[0]),verify_data(smooth,COHORTS[1])
    def hashes(root):return {s["episode_sha"] for s in read(root/"boundaries.json")["spans"] if s["status"]=="included"}
    check(not hashes(weak)&hashes(smooth),"Exact episode overlap across source and target cohorts")
    w,s=load_data(weak,COHORTS[0]),load_data(smooth,COHORTS[1])
    contract=dict(code=contract_code(),weak=digest(weak/"prepared.json"),smooth=digest(smooth/"prepared.json"),
                  scopes=list(SCOPES),horizons=list(HORIZONS),seeds=list(SEEDS),arms=list(ARMS),
                  penalties=list(LAM),budget=8,primary="64-step weak_to_smooth: balanced_conditional vs random; aggregate and high-motion lower, low-motion noninferiority 0.5 mm; descriptive all-robot contrasts")
    cp=out/"contract.json"
    if cp.exists():check(read(cp)==contract,"Experiment contract changed")
    else:write(cp,contract)
    jobs=0;rows=[]
    for scope in SCOPES:
        source=s if scope=="smooth_within" else w
        rs=sorted(map(int,np.unique(source["robot"])))
        for r in sp["robots"]:
            v=rs[(rs.index(r)+1)%len(rs)] if r in rs else rs[0]
            for h in HORIZONS:
                for seed in SEEDS:
                    folder=out/scope/f"robot-{r}"/f"h{h}-s{seed}"
                    mark=folder/"complete.json"
                    if mark.exists():
                        m=read(mark);check(m["contract_sha"]==digest(cp) and all(digest(folder/n)==z for n,z in m["hashes"].items()),"Corrupt completed job")
                    else:
                        if jobs>=limit:return
                        m=make_fold(source,s,r,v,h,seed,scope,folder)
                        m["contract_sha"]=digest(cp);write(mark,m);jobs+=1
                    rows.append(dict(scope=scope,robot=r,horizon=h,seed=seed,metrics=read(folder/"metrics.json")))
    write(out/"summary.json",rows)
    write(out/"complete.json",dict(contract_sha=digest(cp),summary_sha=digest(out/"summary.json"),jobs=len(rows)))
    print("Completed V11 jobs:",len(rows),flush=True)


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--stage",choices=("prepare","evaluate"),required=True)
    a.add_argument("--cohort",choices=COHORTS)
    for k in ("source","weak","smooth","out"):a.add_argument("--"+k,type=Path,required=k=="out")
    a.add_argument("--limit",type=int,default=1)
    p=a.parse_args()
    if p.stage=="prepare":
        if p.source is None or p.cohort is None:a.error("source and cohort required")
        prepare(p.cohort,p.source,p.out)
    else:
        if p.weak is None or p.smooth is None or p.limit<1:a.error("weak, smooth and positive limit required")
        evaluate(p.weak,p.smooth,p.out,p.limit)


if __name__=="__main__":
    main()
