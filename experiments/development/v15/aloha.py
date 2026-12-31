"""Evaluate prespecified multi-view factual forecasts on recorded ALOHA episodes."""
import argparse, hashlib, json, os, re, shutil, subprocess, time
from functools import lru_cache
from pathlib import Path
import numpy as np

DATA="lerobot/aloha_mobile_cabinet"
FAILED_REV="481e9c4e87807d6a6a4d73381dfb45dbc79dd66c"  # upstream metadata deletion commit
REV="4a8678a8ea4ea78891eada9babc1138eac01018f"  # publisher v2.0 metadata and episode files
MODEL="facebook/dinov2-small"
MODEL_REV="8c0210022ead0e9012784aecff426ff6613bf835"
CAMS=("observation.images.cam_high","observation.images.cam_left_wrist")
HORIZONS=(25,100,250)
STRIDE=25
N=85
GRID=np.linspace(0,1,5)
LAM=10.
SEED=20261130

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def read(p): return json.loads(p.read_text())

def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp"); t.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n"); os.replace(t,p)

def save(p,**a):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(".tmp")
    with t.open("wb") as f: np.savez_compressed(f,**a)
    os.replace(t,p)

def split():
    p=np.random.default_rng(SEED).permutation(N)
    return dict(train=p[:55].tolist(),calibration=p[55:70].tolist(),test=p[70:].tolist())

def contract(root):
    d=dict(protocol="aloha-matched-physical-views-v15",dataset=DATA,revision=REV,
           encoder=MODEL,encoder_revision=MODEL_REV,code_sha=sha(Path(__file__)),
           cameras=list(CAMS),fps=50,stride=STRIDE,history=25,horizons=list(HORIZONS),
           common_window_support="all starts through shortest episode minus 250; lengths are metadata only",
           split=split(),ridge=LAM,gate_grid=GRID.tolist(),
           primary="250-step wrist and stale-wrist local gate vs action and blind; episode macro normalized joint-delta RMSE",
           note="Recorded actions only; views are naturally recorded; stale input is synthetic timing corruption. Not a task-success, causal, JEPA, or hardware execution experiment.")
    p=root/"contract.json"
    if p.exists():check(read(p)==d,"Frozen V15 contract changed")
    else:write(p,d)
    return d

def retry(fn):
    from requests.exceptions import ConnectionError, Timeout, HTTPError
    for attempt in range(3):
        try:
            return fn()
        except (ConnectionError, Timeout, HTTPError) as e:
            response=getattr(e,"response",None)
            status=response.status_code if response is not None else None
            if attempt==2 or (isinstance(e,HTTPError) and status not in (408,429,500,502,503,504)):
                raise
            time.sleep(2**attempt)


def fetch(root,name):
    from huggingface_hub import hf_hub_download
    return Path(retry(lambda: hf_hub_download(DATA,name,repo_type="dataset",revision=REV,
                                local_dir=root/"raw",token=False,etag_timeout=30)))


def video_name(i,c):
    return f"videos/chunk-000/{c}/episode_{i:06d}.mp4"


def episode_names(i):
    return [f"data/chunk-000/episode_{i:06d}.parquet",*(video_name(i,v) for v in CAMS)]


def preserve_failed_contract(root):
    p=root/"contract.json"
    if not p.exists() or read(p).get("revision")!=FAILED_REV:
        return
    old=read(p)
    check(old.get("protocol")=="aloha-matched-physical-views-v15" and old.get("dataset")==DATA,
          "Unexpected prior V15 contract")
    check({x.name for x in root.iterdir()} <= {"contract.json","raw"},
          "Prior V15 contains additional evidence; preserve manually, never migrate fitted data")
    # The failed attempt may have downloaded cache metadata. Retain the entire tree.
    dest=root.with_name(root.name+"-failed-481e9c4-"+sha(p)[:12])
    check(not dest.exists(),"Prior failed-attempt archive already exists; preserve both manually")
    os.replace(root,dest)
    root.mkdir()
    shutil.copyfile(dest/"contract.json",root/"failed-attempt-contract.json")
    print("Preserved unexecuted V15 contract and cache:",dest,flush=True)


def verify_metadata(m,episodes):
    check(m["codebase_version"]=="v2.0" and m["robot_type"]=="aloha" and m["fps"]==50
          and m["total_episodes"]==N and m["total_frames"]==127500
          and m["chunks_size"]==1000 and m["total_tasks"]==1,"Publisher metadata mismatch")
    check(m["data_path"]=="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
          and m["video_path"]=="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
          "Unexpected publisher path templates")
    f=m["features"]
    check(all(f[k]["shape"]==[14] for k in ("observation.state","action")),"Joint dimensions mismatch")
    for k in CAMS:
        check(f[k]["dtype"]=="video" and f[k]["shape"]==[480,640,3]
              and f[k]["video_info"]["video.codec"]=="av1"
              and f[k]["video_info"]["video.fps"]==50,"Camera metadata mismatch: "+k)
    check(len(episodes)==N and sorted(e["episode_index"] for e in episodes)==list(range(N)),
          "Incomplete or duplicate publisher episodes")
    lengths={str(e["episode_index"]):e["length"] for e in episodes}
    check(all(type(n) is int and n>300 for n in lengths.values()) and sum(lengths.values())==127500,
          "Invalid publisher episode lengths")
    return lengths


def preflight(root):
    from huggingface_hub import HfApi, hf_hub_download
    api=HfApi(token=False)
    info=retry(lambda: api.dataset_info(DATA,revision=REV,files_metadata=True))
    check(info.sha==REV,"Dataset revision mismatch")
    files={s.rfilename:s for s in info.siblings}
    required=["meta/info.json","meta/episodes.jsonl",*(n for i in range(N) for n in episode_names(i))]
    missing=sorted(set(required)-set(files))
    check(not missing,"Pinned dataset missing required paths: "+str(missing[:10]))
    meta,ep=(fetch(root,n) for n in required[:2])
    m=read(meta)
    episodes=[json.loads(line) for line in ep.read_text().splitlines() if line.strip()]
    lengths=verify_metadata(m,episodes)
    sizes={n:files[n].size for n in required}
    check(all(type(v) is int and v>0 for v in sizes.values()),"Publisher file sizes unavailable")
    check(all((root/"raw"/n).stat().st_size==sizes[n] for n in required[:2]),"Publisher metadata size mismatch")
    remaining=sum(v for n,v in sizes.items() if not (root/"raw"/n).is_file())
    check(shutil.disk_usage(root).free>remaining+512*1024**2,"Insufficient disk for official recordings and evidence")
    modelinfo=retry(lambda: api.model_info(MODEL,revision=MODEL_REV))
    check(modelinfo.sha==MODEL_REV,"Encoder revision mismatch")
    names=("config.json","preprocessor_config.json","model.safetensors")
    check(set(names)<={s.rfilename for s in modelinfo.siblings},"Pinned encoder missing required files")
    # Load the same pinned weights locally; record their actual binary identities.
    model_paths={n:Path(retry(lambda n=n: hf_hub_download(MODEL,n,revision=MODEL_REV,
                 local_dir=root/"encoder",token=False,etag_timeout=30))) for n in names}
    record=dict(dataset=DATA,revision=REV,encoder=MODEL,encoder_revision=MODEL_REV,
                file_sizes=sizes,episode_lengths=lengths,metadata_sha256={n:sha(root/"raw"/n) for n in required[:2]},
                encoder_sha256={n:sha(p) for n,p in model_paths.items()})
    p=root/"source-inventory.json"
    if p.exists():check(read(p)==record,"Pinned source inventory changed")
    else:write(p,record)
    print("Publisher inventory verified:",N,"episodes,",N*len(CAMS),"videos,",N,"parquet files",flush=True)
    return m,record


@lru_cache(maxsize=1)
def decoder():
    import imageio_ffmpeg
    for ff in dict.fromkeys([imageio_ffmpeg.get_ffmpeg_exe(),shutil.which("ffmpeg")]):
        if not ff:continue
        q=subprocess.run([ff,"-hide_banner","-decoders"],capture_output=True,text=True)
        if q.returncode==0 and re.search(r"\blibdav1d\b",q.stdout):
            return ff
    raise RuntimeError("No FFmpeg libdav1d AV1 decoder available; do not substitute frames")


def decode(p,n):
    ff=decoder()
    # showinfo before sampling verifies the full decoded frame count, not only samples.
    cmd=[ff,"-hide_banner","-v","info","-threads","1","-c:v","libdav1d","-i",str(p),
         "-map","0:v:0","-an","-filter_threads","1","-vf",
         r"showinfo,select=not(mod(n\,25)),scale=224:224",
         "-fps_mode","passthrough","-threads:v","1","-f","rawvideo","-pix_fmt","rgb24","-"]
    q=subprocess.run(cmd,capture_output=True)
    check(q.returncode==0,"AV1 decode failed: "+str(p)+"\n"+q.stderr.decode(errors="replace")[-2000:])
    log=q.stderr.decode(errors="replace")
    indices=[int(k) for k in re.findall(r"\bn:\s*(\d+)\s+pts:",log)]
    check(indices==list(range(n)),"Full video/table frame count mismatch: "+str(p))
    x=np.frombuffer(q.stdout,np.uint8).reshape(-1,224,224,3)
    check(len(x)==len(range(0,n,STRIDE)),"Sampled video/table length mismatch")
    return x


def prepare(root):
    import torch
    import pyarrow.parquet as pq
    from transformers import AutoImageProcessor,AutoModel
    import importlib.metadata as md
    check(torch.cuda.is_available(),"Select Kaggle GPU for V15")
    preserve_failed_contract(root)
    # Validate existing corrected contract before making network changes.
    if (root/"contract.json").exists():contract(root)
    m,source=preflight(root)
    decoder()
    c=contract(root)
    meta=root/"raw/meta/info.json"
    versions={k:md.version(k) for k in ("numpy","torch","transformers","pyarrow","huggingface_hub","imageio-ffmpeg")}
    runtime=dict(versions=versions,device="cuda" if torch.cuda.is_available() else "cpu",
                 metadata_sha=sha(meta), source_inventory_sha=sha(root/"source-inventory.json"),
                 decoder_sha=sha(Path(decoder())), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    rp=root/"runtime.json"
    if rp.exists():check(read(rp)==runtime,"Runtime changed; preserve old cache and use fresh root")
    else:write(rp,runtime)
    model=processor=None; counts=0; lengths={}
    for i in range(N):
        p=root/"features"/f"{i:03d}.npz"; receipt=p.with_suffix(".json")
        names=episode_names(i)
        paths=[fetch(root,k) for k in names]
        check(all(p.stat().st_size==source["file_sizes"][k] for k,p in zip(names,paths)),"Publisher file size mismatch")
        hashes={k:sha(v) for k,v in zip(names,paths)}
        if receipt.exists():
            q=read(receipt);check(q["sources"]==hashes and q["sha"]==sha(p)
                and q["contract_sha"]==sha(root/"contract.json")
                and q["frames"]==source["episode_lengths"][str(i)],"Feature receipt mismatch")
            counts+=q["frames"];lengths[str(i)]=q["frames"];continue
        t=pq.read_table(paths[0],columns=["observation.state","action","frame_index","episode_index","timestamp"])
        def col(k):return np.asarray(t[k].to_pylist())
        s,a=col("observation.state").astype(np.float32),col("action").astype(np.float32)
        n=len(s)
        check(n==source["episode_lengths"][str(i)],"Publisher episode length mismatch")
        check(s.shape==a.shape==(n,14) and n>300 and np.isfinite(s).all() and np.isfinite(a).all(),"Invalid joint data")
        np.testing.assert_array_equal(col("frame_index").ravel(),np.arange(n))
        check(np.all(col("episode_index")==i),"Wrong episode")
        np.testing.assert_allclose(np.diff(col("timestamp").ravel()),.02,atol=1e-4,rtol=0)
        if model is None:
            processor=AutoImageProcessor.from_pretrained(root/"encoder",use_fast=False,local_files_only=True)
            model=AutoModel.from_pretrained(root/"encoder",use_safetensors=True,local_files_only=True).to(runtime["device"]).eval()
            check(model.config.hidden_size==384,"Wrong encoder width")
        zz=[]
        for path in paths[1:]:
            images=decode(path,n); parts=[]
            with torch.inference_mode():
                for j in range(0,len(images),16):
                    inputs=processor(images=list(images[j:j+16]),do_resize=False,do_center_crop=False,return_tensors="pt")
                    out=model(pixel_values=inputs["pixel_values"].to(runtime["device"])).last_hidden_state[:,0]
                    parts.append(torch.nn.functional.normalize(out.float(),dim=1).cpu().numpy())
            z=np.concatenate(parts).astype(np.float32)
            check(z.shape==(len(range(0,n,STRIDE)),384) and np.isfinite(z).all(),"Invalid actual image embeddings")
            zz.append(z)
        save(p,state=s,action=a,embedding=np.stack(zz))
        write(receipt,dict(sources=hashes,sha=sha(p),frames=n,contract_sha=sha(root/"contract.json")))
        counts+=n;lengths[str(i)]=n;print("Verified physical episode",i,flush=True)
    check(counts==m["total_frames"],"Incomplete physical source inventory")
    write(root/"prepared.json",dict(episodes=N,frames=counts,lengths=lengths,contract_sha=sha(root/"contract.json"),
        source_inventory_sha=sha(root/"source-inventory.json"),
        receipts={str(i):sha(root/"features"/f"{i:03d}.json") for i in range(N)}))

def load(root):
    c=contract(root); m=read(root/"prepared.json")
    check(m["episodes"]==N and m["frames"]==127500 and m["contract_sha"]==sha(root/"contract.json")
          and m["source_inventory_sha"]==sha(root/"source-inventory.json"),"Incomplete preparation")
    rows=[]
    for i in range(N):
        p=root/"features"/f"{i:03d}.npz"; r=p.with_suffix(".json")
        check(sha(r)==m["receipts"][str(i)] and sha(p)==read(r)["sha"],"Changed physical evidence")
        with np.load(p,allow_pickle=False) as z: rows.append({k:z[k] for k in z.files})
    return c,rows

def examples(rows,ids,h,view,stale,scale):
    sm,ss,am,ast=scale
    xs=[]; vs=[]; acts=[]; ys=[]; ep=[]; time=[]
    for i in ids:
        d=rows[i]; s=(d["state"]-sm)/ss; a=(d["action"]-am)/ast
        # Identical physical windows across all horizons and conditions.
        t=np.arange(50,min(len(r["state"]) for r in rows)-max(HORIZONS),STRIDE)
        v=d["embedding"][view]; shift=int(stale)
        xs.append(np.c_[s[t],s[t]-s[t-25]])
        vs.append(np.c_[v[t//25-shift],v[t//25-1-shift]])
        acts.append(np.stack([a[k:k+h].reshape(5,h//5,14).mean(1).ravel() for k in t]))
        ys.append(s[t+h]-s[t]); ep.extend([i]*len(t));time.extend(t.tolist())
    return tuple(np.concatenate(v) for v in (xs,vs,acts,ys))+(np.array(ep),np.array(time))

def fit(x,y):
    mu=x.mean(0); sd=np.maximum(x.std(0),1e-6)
    a=np.c_[np.ones(len(x)),(x-mu)/sd]
    beta=np.linalg.solve(a.T@a+LAM*np.eye(a.shape[1]),a.T@y)
    return mu,sd,beta

def predict(f,x):
    mu,sd,beta=f
    return np.c_[np.ones(len(x)),(x-mu)/sd]@beta

def loss(y,p):return np.sqrt(np.mean((y-p)**2,axis=1))

def macro(e,ids):
    return np.array([e[ids==i].mean() for i in np.unique(ids)])

def mix(blind,action,alpha):return blind+alpha[:,None]*(action-blind)

def bins(x,b,a,thr):
    return 2*(np.linalg.norm(x[:,14:],axis=1)>thr[0]).astype(int)+(loss(b,a)>thr[1]).astype(int)

def gate(y,b,a,ep,g,n):
    out=np.zeros(n)
    for k in range(n):
        q=g==k
        if q.any():
            out[k]=min(GRID,key=lambda w:macro(loss(y[q],b[q]+w*(a[q]-b[q])),ep[q]).mean())
    return out

def designs(x,v,a):
    return dict(state_blind=x,state_action=np.c_[x,a],blind=np.c_[x,v],action=np.c_[x,v,a])

def summary(y,p,ep):
    e=loss(y,p); vals=macro(e,ep)
    return dict(mean=float(vals.mean()),episodes=len(vals),p95_window=float(np.quantile(e,.95)))

def evaluate(root):
    c,rows=load(root); tr,ca,te=(c["split"][k] for k in ("train","calibration","test"))
    s=np.concatenate([rows[i]["state"] for i in tr]);a=np.concatenate([rows[i]["action"] for i in tr])
    scale=tuple(np.asarray(v,np.float64) for v in (s.mean(0),np.maximum(s.std(0),1e-6),a.mean(0),np.maximum(a.std(0),1e-6)))
    out=root/"results"; out.mkdir(exist_ok=True)
    if (out/"complete.json").exists():
        raise RuntimeError("Completed result exists; audit it instead of refitting")
    allreports={}
    for h in HORIZONS:
        x,v,a,y,ep,t=examples(rows,tr,h,0,False,scale)
        train=designs(x,v,a); models={k:fit(w,y) for k,w in train.items()}
        b0=predict(models["blind"],train["blind"]);a0=predict(models["action"],train["action"])
        thr=np.array([np.median(np.linalg.norm(x[:,14:],axis=1)),np.median(loss(b0,a0))])
        x,v,a,y,ep,t=examples(rows,ca,h,0,False,scale); d=designs(x,v,a)
        b=predict(models["blind"],d["blind"]); p=predict(models["action"],d["action"])
        local=gate(y,b,p,ep,bins(x,b,p,thr),4); glob=gate(y,b,p,ep,np.zeros(len(ep),int),1)
        payload=dict(thresholds=thr,local=local,global_alpha=glob)
        payload.update({f"scale_{j}":v for j,v in enumerate(scale)})
        for k,f in models.items():
            for j,vv in enumerate(f):payload[f"{k}_{j}"]=vv
        save(out/f"h{h}-models.npz",**payload)
        reports={}
        for name,view,stale in (("high",0,False),("wrist",1,False),("stale_wrist",1,True)):
            x,v,a,y,ep,t=examples(rows,te,h,view,stale,scale); d=designs(x,v,a)
            pred={k:predict(f,d[k]) for k,f in models.items()}
            b,p=pred["blind"],pred["action"]
            pred.update(persistence=np.zeros_like(y),global_mix=mix(b,p,np.full(len(y),glob[0])),
                        local=mix(b,p,local[bins(x,b,p,thr)]))
            # Negative input control: same time index in a different held-out episode.
            other=np.roll(np.arange(len(te)),1); length=len(ep)//len(te)
            check(length*len(te)==len(ep) and np.array_equal(t.reshape(len(te),length),
                  np.broadcast_to(t[:length],(len(te),length))),"Unmatched temporal rows")
            aa=a.reshape(len(te),length,-1)[other].reshape(a.shape)
            pred["wrong_action"]=predict(models["action"],np.c_[x,v,aa])
            save(out/f"h{h}-{name}.npz",actual=y,episode=ep,step=t,**{"pred_"+k:w for k,w in pred.items()})
            reports[name]={k:summary(y,w,ep) for k,w in pred.items()}
        allreports[str(h)]=reports;print(h,json.dumps(reports),flush=True)
    write(out/"summary.json",allreports)
    write(out/"complete.json",dict(status="v15_factual_forecasts_saved",contract_sha=sha(root/"contract.json"),
        files={p.name:sha(p) for p in sorted(out.glob("*.npz"))},summary_sha=sha(out/"summary.json")))

def audit(root):
    c,rows=load(root); out=root/"results"; m=read(out/"complete.json")
    check(m["contract_sha"]==sha(root/"contract.json") and m["summary_sha"]==sha(out/"summary.json"),"Result contract mismatch")
    check(len(m["files"])==12 and all(sha(out/k)==v for k,v in m["files"].items()),"Missing/changed outputs")
    reports=read(out/"summary.json"); te=c["split"]["test"]; tr=c["split"]["train"]
    s=np.concatenate([rows[i]["state"] for i in tr]);a=np.concatenate([rows[i]["action"] for i in tr])
    expected=(s.mean(0),np.maximum(s.std(0),1e-6),a.mean(0),np.maximum(a.std(0),1e-6))
    contrasts={}; count=0
    for h in HORIZONS:
        with np.load(out/f"h{h}-models.npz",allow_pickle=False) as z:
            scale=tuple(z[f"scale_{j}"] for j in range(4))
            for x,y in zip(scale,expected):np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)
            models={k:tuple(z[f"{k}_{j}"] for j in range(3)) for k in ("state_blind","state_action","blind","action")}
            thr=z["thresholds"]; local=z["local"]; glob=z["global_alpha"]
        xx,vv,aa,yy,ee,tt=examples(rows,tr,h,0,False,scale); dd=designs(xx,vv,aa)
        bb=predict(models["blind"],dd["blind"]); pp=predict(models["action"],dd["action"])
        np.testing.assert_allclose(thr,[np.median(np.linalg.norm(xx[:,14:],axis=1)),np.median(loss(bb,pp))],atol=1e-10,rtol=1e-8)
        xx,vv,aa,yy,ee,tt=examples(rows,c["split"]["calibration"],h,0,False,scale); dd=designs(xx,vv,aa)
        bb=predict(models["blind"],dd["blind"]); pp=predict(models["action"],dd["action"])
        np.testing.assert_array_equal(local,gate(yy,bb,pp,ee,bins(xx,bb,pp,thr),4))
        np.testing.assert_array_equal(glob,gate(yy,bb,pp,ee,np.zeros(len(ee),int),1))
        for name,view,stale in (("high",0,False),("wrist",1,False),("stale_wrist",1,True)):
            x,v,a,y,ep,t=examples(rows,te,h,view,stale,scale);d=designs(x,v,a)
            pred={k:predict(f,d[k]) for k,f in models.items()}
            b,p=pred["blind"],pred["action"]
            pred.update(persistence=np.zeros_like(y),global_mix=mix(b,p,np.full(len(y),glob[0])),
                        local=mix(b,p,local[bins(x,b,p,thr)]))
            aa=np.roll(a.reshape(len(te),len(ep)//len(te),-1),1,axis=0).reshape(a.shape)
            pred["wrong_action"]=predict(models["action"],np.c_[x,v,aa])
            with np.load(out/f"h{h}-{name}.npz",allow_pickle=False) as z:
                for k,w in (("actual",y),("episode",ep),("step",t)):np.testing.assert_array_equal(z[k],w)
                for k,w in pred.items():
                    np.testing.assert_allclose(z["pred_"+k],w,atol=1e-10,rtol=1e-8)
                    q=summary(y,w,ep)
                    for key,val in q.items():np.testing.assert_allclose(val,reports[str(h)][name][k][key],rtol=1e-8,atol=1e-10)
                    count+=len(y)
            if h==250 and name!="high":
                contrasts[name]={}
                for k in ("action","blind","global_mix"):
                    diff=macro(loss(y,pred["local"])-loss(y,pred[k]),ep)
                    rng=np.random.default_rng(SEED)
                    draws=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(1)
                    contrasts[name][k]=dict(mean=float(diff.mean()),episode_deltas=diff.tolist(),
                        percentile95=np.quantile(draws,[.025,.975]).tolist())
    passed=all(contrasts[n][k]["mean"]<0 for n in contrasts for k in ("action","blind"))
    write(out/"audit.json",dict(status="v15_saved_coefficients_replayed",prediction_rows=count,
        contrasts=contrasts,primary_descriptive_pass=passed,
        note="Episode bootstrap descriptive; no physical task success, causal effect or safety certification."))

def media(root):
    from PIL import Image
    c,rows=load(root); out=root/"results"; check(read(out/"audit.json")["status"]=="v15_saved_coefficients_replayed","Audit first")
    dest=root/"media";dest.mkdir(exist_ok=True); records=[]
    # Fixed extreme-error selection on held-out observed outcomes, not task labels.
    for name,view in (("high",0),("wrist",1)):
        with np.load(out/f"h250-{name}.npz",allow_pickle=False) as z:
            err=loss(z["actual"],z["pred_local"])
            for label,j in (("lowest_error",int(np.argmin(err))),("highest_error",int(np.argmax(err)))):
                i=int(z["episode"][j]);t=int(z["step"][j]); p=fetch(root,video_name(i,CAMS[view]))
                check(sha(p)==read(root/"features"/f"{i:03d}.json")["sources"][video_name(i,CAMS[view])],"Media source changed")
                frames=decode(p,len(rows[i]["state"]))
                strip=np.concatenate([frames[k//25] for k in (t,t+100,t+250)],axis=1)
                file=dest/f"{name}-{label}-episode{i}-step{t}.png";Image.fromarray(strip).save(file)
                movie=dest/f"{name}-{label}-episode{i}-step{t}.mp4"
                subprocess.run([decoder(),"-v","error","-y","-ss",str(t/50),"-c:v","libdav1d","-i",str(p),
                    "-t","5","-map","0:v:0","-c:v","libx264","-pix_fmt","yuv420p",str(movie)],check=True)
                records.append(dict(camera=CAMS[view],episode=i,start=t,horizon=250,normalized_joint_rmse=float(err[j]),
                    selection=label,source_sha=sha(p),image=file.name,image_sha=sha(file),video=movie.name,video_sha=sha(movie)))
    write(dest/"manifest.json",dict(records=records,note="Actual recorded frames; lowest/highest prediction error, not task success/failure."))

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",choices=("prepare","evaluate","audit","media"),required=True)
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True);globals()[a.stage](a.root)

if __name__=="__main__":main()
