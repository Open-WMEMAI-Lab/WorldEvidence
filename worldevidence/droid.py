"""Action-conditioned forecasting on recorded DROID trajectories."""
import argparse,hashlib,json,subprocess,os
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import imageio_ffmpeg
from huggingface_hub import snapshot_download, hf_hub_download
import importlib.metadata as md
from .empirical import ci

REPO="lerobot/droid_100"
REV="16cf0ac8bcd61bcf7362ea4894d49a462c1b6bab"
CAM="observation.images.exterior_image_1_left"
HORIZONS=(1,4,16)
MODES=("state_action","history_action","visual_history_action")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def preflight():
    versions={p:md.version(p) for p in ("numpy","pyarrow","huggingface_hub","imageio-ffmpeg")}
    import pyarrow as pa
    # Exercise the actual Arrow/NumPy conversion, not just package metadata.
    np.testing.assert_array_equal(pa.array(np.arange(3)).to_numpy(),np.arange(3))
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    dec=subprocess.check_output([ff,"-hide_banner","-decoders"],stderr=subprocess.STDOUT,text=True)
    if "libdav1d" not in dec:raise RuntimeError("AV1 libdav1d decoder unavailable")
    print("Runtime dependencies:",versions,"AV1 decoder: libdav1d",flush=True)
    return versions

def paths(i):
    return f"data/chunk-000/episode_{i:06d}.parquet",f"videos/chunk-000/{CAM}/episode_{i:06d}.mp4"

def episode(root,i):
    pn,vn=paths(i);p=root/pn;v=root/vn
    table=pq.read_table(p,columns=["observation.state","action","frame_index","episode_index","task_index","timestamp"])
    def col(n):return np.asarray(table[n].to_pylist())
    s,a=col("observation.state").astype(float),col("action").astype(float)
    n=len(s);np.testing.assert_array_equal(col("frame_index").ravel(),np.arange(n))
    assert np.all(col("episode_index")==i) and s.shape==a.shape==(n,7) and np.isfinite(s).all() and np.isfinite(a).all()
    np.testing.assert_allclose(np.diff(col("timestamp").ravel()),1/15,atol=1e-4,rtol=0)
    # Use actual AV1 frames, in display order, without resampling time.
    raw=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-threads","1","-c:v","libdav1d","-i",str(v),"-map","0:v:0","-vf","scale=16:9","-fps_mode","passthrough","-f","rawvideo","-pix_fmt","rgb24","-"],stderr=subprocess.PIPE)
    im=np.frombuffer(raw,np.uint8).reshape(-1,9*16*3).astype(float)/255
    if len(im)!=n:raise RuntimeError(f"Video/action alignment mismatch: {i}: {len(im)} != {n}")
    tasks=sorted(map(int,np.unique(col("task_index"))))
    return dict(s=s,a=a,im=im,tasks=tasks,id=i),{pn:sha(p),vn:sha(v)}

def write_json(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    t.write_text(json.dumps(obj,indent=2,allow_nan=False))
    os.replace(t,p)

def cached_episode(root,i,cache,versions):
    pn,vn=paths(i)
    sources={name:sha(root/name) for name in (pn,vn)}
    p=cache/f"{i:06d}.npz";marker=p.with_suffix(".json")
    contract=dict(revision=REV,source_sha256=sources,versions=versions,decoder="libdav1d-16x9-rgb24-passthrough-v1")
    if p.is_file() and marker.is_file():
        r=json.loads(marker.read_text())
        if r.get("contract")==contract and r.get("sha256")==sha(p):
            with np.load(p,allow_pickle=False) as z:
                row=dict(s=z["s"],a=z["a"],im=z["im"],tasks=z["tasks"].tolist(),id=i)
            return row,sources
    row,h=episode(root,i)
    if h!=sources:raise RuntimeError("Source changed during decoding")
    cache.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    with t.open("wb") as f:np.savez_compressed(f,s=row["s"],a=row["a"],im=row["im"],tasks=row["tasks"])
    os.replace(t,p);write_json(marker,dict(contract=contract,sha256=sha(p)))
    return row,h

def load(work,cache,local_only=False):
    versions=preflight()
    work.mkdir(parents=True,exist_ok=True)
    expected=["meta/info.json",*(name for i in range(100) for name in paths(i))]
    if local_only:
        missing=[name for name in expected if not (work/name).is_file()]
        if missing:raise RuntimeError(f"Local pinned DROID download incomplete: {len(missing)} missing files; first: {missing[:3]}. Use without --local-only to restore.")
        root=work
        print("Using existing 201 source files; no network download.",flush=True)
    else:
        root=Path(snapshot_download(REPO,repo_type="dataset",revision=REV,local_dir=work,
            allow_patterns=["meta/info.json","data/chunk-000/*.parquet",f"videos/chunk-000/{CAM}/*.mp4"],max_workers=4))
    m=json.loads((root/"meta/info.json").read_text())
    if m["total_episodes"]!=100 or m["fps"]!=15:raise RuntimeError("Unexpected official dataset metadata")
    rows=[];hashes={};total=0
    for i in range(100):
        row,h=cached_episode(root,i,cache,versions)
        rows.append(row);hashes.update(h);total+=len(row["s"])
        if (i+1)%10==0:print("Original real robot episodes verified:",i+1,flush=True)
    if total!=m["total_frames"]:raise RuntimeError("Total frame count mismatch")
    hashes["meta/info.json"]=sha(root/"meta/info.json")
    return rows,hashes,versions
def split(rows,kind):
    rng=np.random.default_rng(20261126)
    if kind=="episode":
        v=rng.permutation(len(rows));parts=[list(map(int,v[:70])),list(map(int,v[70:85])),list(map(int,v[85:]))];excluded=[]
    else:
        tasks=rng.permutation(sorted({t for e in rows for t in e["tasks"]}));n=len(tasks);sets=[set(tasks[:int(.7*n)]),set(tasks[int(.7*n):int(.85*n)]),set(tasks[int(.85*n):])]
        parts=[[],[],[]];excluded=[]
        for e in rows:
            matches=[j for j,t in enumerate(sets) if set(e["tasks"])<=t]
            if len(matches)==1:parts[matches[0]].append(e["id"])
            else:excluded.append(e["id"])
    flat=[i for part in parts for i in part]+excluded
    if sorted(flat)!=list(range(len(rows))):raise RuntimeError("Invalid episode split coverage")
    if kind=="task_disjoint":
        groups=[{t for i in part for t in rows[i]["tasks"]} for part in parts]
        if any(groups[i]&groups[j] for i in range(3) for j in range(i+1,3)):raise RuntimeError("Task leakage")
    return parts,excluded
def window_starts(n,h):
    return np.arange(8,n-h,4,dtype=np.int64)

def eligibility(rows,ids,h):
    counts={str(i):len(window_starts(len(rows[i]["s"]),h)) for i in ids}
    eligible=[i for i in ids if counts[str(i)]>0]
    excluded=[dict(episode=i,frames=len(rows[i]["s"]),required_frames=8+h+1,reason="no_valid_prediction_window") for i in ids if not counts[str(i)]]
    return dict(assigned_episodes=list(ids),eligible_episodes=eligible,excluded=excluded,windows_by_episode=counts,windows=sum(counts.values()))

def samples(rows,ids,h,mode,scale):
    xs=[];ys=[];ids_out=[]
    mean,std,amean,astd=scale
    for i in ids:
        d=rows[i];s=(d["s"]-mean)/std;a=(d["a"]-amean)/astd;im=d["im"]
        t=window_starts(len(s),h)
        if not len(t):raise RuntimeError("Eligibility was not applied before sampling")
        act=np.stack([a[t+k] for k in range(h)],1).reshape(len(t),-1)
        parts=[s[t],act]
        if mode!="state_action":parts.append(s[t]-s[t-8])
        if mode=="visual_history_action":parts.extend([im[t],im[t]-im[t-8]])
        xs.append(np.concatenate(parts,1));ys.append(np.c_[s[t+h]-s[t],im[t+h]-im[t]]);ids_out.extend([i]*len(t))
    if set(ids_out)!=set(ids):raise RuntimeError("Episode too short; protocol does not silently drop it")
    return np.concatenate(xs),np.concatenate(ys),np.asarray(ids_out)
def errors(pred,y):
    return np.stack([np.mean((pred[:,:7]-y[:,:7])**2,1),np.mean((pred[:,7:]-y[:,7:])**2,1)],1)
def episode_errors(e,ep,ids):
    return np.stack([e[ep==i].mean(0) for i in ids])

def interval(v):
    if len(v)==1:return dict(mean=float(v[0]),lo=None,hi=None)
    return ci(v)

def evaluate_group(rows,kind,h,cover):
    train,val,test=[cover[k]["eligible_episodes"] for k in ("train","validation","test")]
    if not train or not val or not test:
        return dict(status="not_estimable",reason="No eligible episodes in at least one assigned partition",summary={},records=[])
    s=np.concatenate([rows[i]["s"] for i in train]);ac=np.concatenate([rows[i]["a"] for i in train])
    scale=(s.mean(0),np.maximum(s.std(0),1e-6),ac.mean(0),np.maximum(ac.std(0),1e-6))
    result={};records=[];by_mode={};models={}
    for mode in MODES:
        x,y,_=samples(rows,train,h,mode,scale)
        vx,vy,_=samples(rows,val,h,mode,scale)
        tx,ty,ep=samples(rows,test,h,mode,scale)
        if (len(x),len(vx),len(tx))!=tuple(cover[k]["windows"] for k in ("train","validation","test")):
            raise RuntimeError("Window coverage mismatch")
        x=np.c_[np.ones(len(x)),x];vx=np.c_[np.ones(len(vx)),vx];tx=np.c_[np.ones(len(tx)),tx]
        gram=x.T@x;rhs=x.T@y;best=None
        for lam in (.1,1.,10.,100.):
            beta=np.linalg.solve(gram+lam*np.eye(len(gram)),rhs)
            loss=float(errors(vx@beta,vy).mean(0).sum())
            if best is None or loss<best[0]:best=(loss,lam,beta)
        rr=episode_errors(errors(tx@best[2],ty),ep,test)
        if not np.isfinite(rr).all():raise RuntimeError("Nonfinite prediction errors")
        by_mode[mode]=rr;models[mode]=dict(ridge=best[1],validation_loss=best[0],beta=best[2])
        result[mode]=dict(ridge=best[1],state_mse=interval(rr[:,0]),rgb_mse=interval(rr[:,1]))
        if mode=="state_action":
            pp=episode_errors(errors(np.zeros_like(ty),ty),ep,test);by_mode["persistence"]=pp
            result["persistence"]=dict(state_mse=interval(pp[:,0]),rgb_mse=interval(pp[:,1]))
    for mode,rr in by_mode.items():
        for i,v in zip(test,rr):
            records.append(dict(split=kind,horizon=h,mode=mode,episode=i,windows=cover["test"]["windows_by_episode"][str(i)],state_mse=float(v[0]),rgb_mse=float(v[1])))
    paired={}
    for mode in MODES:
        diff=by_mode[mode]-by_mode["persistence"]
        paired[mode+"_minus_persistence"]={k:interval(diff[:,j]) for j,k in enumerate(("state_mse","rgb_mse"))}
    return dict(status="evaluated",summary=result,paired=paired,records=records),models,scale

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--local-only",action="store_true");a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    rows,hashes,versions=load(a.work,a.work.parent/"droid-decoded-cache",a.local_only)
    splits={};coverage={}
    roles=("train","validation","test")
    for kind in ("episode","task_disjoint"):
        parts,excluded=split(rows,kind)
        splits[kind]=dict(zip(roles,parts));splits[kind]["quarantined_mixed_task_episodes"]=excluded
        coverage[kind]={str(h):{role:eligibility(rows,ids,h) for role,ids in zip(roles,parts)} for h in HORIZONS}
        for h in HORIZONS:
            c=coverage[kind][str(h)]
            print("Eligibility",kind,h,{k:dict(eligible=len(v["eligible_episodes"]),excluded=v["excluded"],windows=v["windows"]) for k,v in c.items()},flush=True)
    contract=dict(protocol="droid-factual-horizon-eligibility-v2",repo=REPO,revision=REV,source_sha256=hashes,versions=versions,
                  code_sha256=sha(Path(__file__)),bootstrap_code_sha256=sha(Path(__file__).with_name("empirical.py")),
                  fps=15,episode_lengths={str(r["id"]):len(r["s"]) for r in rows},splits=splits,coverage=coverage,
                  history=8,stride=4,horizons=list(HORIZONS),modes=list(MODES),camera=CAM,feature_resolution=[9,16])
    cp=a.out/"contract.json"
    if cp.exists() and json.loads(cp.read_text())!=contract:raise RuntimeError("Changed experimental contract: use a new result directory")
    write_json(cp,contract);write_json(a.out/"splits.json",splits);write_json(a.out/"eligibility.json",coverage)
    (a.out/"complete.json").unlink(missing_ok=True)
    reports={};records=[];groups={}
    for kind in splits:
        reports[kind]={}
        for h in HORIZONS:
            c=coverage[kind][str(h)];name=f"{kind}-{h}";p=a.out/"groups"/(name+".json");mp=p.with_suffix(".npz")
            receipt=p.with_suffix(".receipt.json")
            if p.exists() and receipt.exists():
                r=json.loads(receipt.read_text())
                if r.get("contract_sha")==sha(cp) and r.get("result_sha")==sha(p) and (r.get("model_sha") is None or (mp.exists() and r["model_sha"]==sha(mp))):
                    group=json.loads(p.read_text())
                else:raise RuntimeError(f"Invalid checkpoint: {name}")
            else:
                outcome=evaluate_group(rows,kind,h,c)
                if isinstance(outcome,tuple):
                    group,models,scale=outcome
                    payload={f"{mode}_beta":v["beta"] for mode,v in models.items()}
                    payload.update(zip(("state_mean","state_std","action_mean","action_std"),scale))
                    mp.parent.mkdir(parents=True,exist_ok=True);t=mp.with_suffix(".tmp")
                    with t.open("wb") as f:np.savez_compressed(f,**payload)
                    os.replace(t,mp)
                    group["validation_selection"]={mode:{k:v[k] for k in ("ridge","validation_loss")} for mode,v in models.items()}
                else:group=outcome
                write_json(p,group);write_json(receipt,dict(contract_sha=sha(cp),result_sha=sha(p),model_sha=sha(mp) if group["status"]=="evaluated" else None))
            expected={(mode,i) for mode in (*MODES,"persistence") for i in c["test"]["eligible_episodes"]} if group["status"]=="evaluated" else set()
            observed=[(r["mode"],r["episode"]) for r in group["records"]]
            if set(observed)!=expected or len(observed)!=len(expected):raise RuntimeError("Incomplete or duplicated episode records")
            for r in group["records"]:
                if r["split"]!=kind or r["horizon"]!=h or r["windows"]!=c["test"]["windows_by_episode"][str(r["episode"])] or not all(np.isfinite(r[k]) and r[k]>=0 for k in ("state_mse","rgb_mse")):raise RuntimeError("Invalid episode record")
            reports[kind][str(h)]={k:v for k,v in group.items() if k!="records"}
            records.extend(group["records"]);groups[name]=group["status"]
            print(name,json.dumps(reports[kind][str(h)]),flush=True)
    # Compare horizons on a common TEST subset as a descriptive sensitivity check.
    # Each horizon retains its own eligible training/validation subset.
    common={}
    for kind in splits:
        ids=set.intersection(*(set(coverage[kind][str(h)]["test"]["eligible_episodes"]) for h in HORIZONS))
        common[kind]=dict(episodes=sorted(ids),results={})
        for h in HORIZONS:
            r={}
            for mode in (*MODES,"persistence"):
                vals=[v for v in records if v["split"]==kind and v["horizon"]==h and v["mode"]==mode and v["episode"] in ids]
                if len(vals)==len(ids) and vals:
                    r[mode]={k:interval(np.asarray([v[k] for v in vals])) for k in ("state_mse","rgb_mse")}
            common[kind]["results"][str(h)]=r
    write_json(a.out/"summary.json",reports);write_json(a.out/"records.json",records);write_json(a.out/"common_test_subset.json",common)
    write_json(a.out/"complete.json",dict(status="real_robot_offline_factual_prediction" if all(v=="evaluated" for v in groups.values()) else "real_robot_offline_partial_estimability",
        repo=REPO,revision=REV,episodes=len(rows),frames=sum(len(r["s"]) for r in rows),source_sha256=hashes,camera=CAM,feature_resolution=[9,16],
        records=len(records),groups=groups,contract_sha=sha(cp),summary_sha=sha(a.out/"summary.json"),records_sha=sha(a.out/"records.json"),
        note="Observed recorded action-conditioned prediction only. Horizon-specific eligibility; no padding, no simulated replacement, no hardware policy deployment. Pointwise episode bootstrap; one-episode cohorts have no interval. Common test subset descriptive; fits may differ by horizon."))
if __name__=="__main__":main()
