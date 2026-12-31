"""Evaluate V8 branch effects with a supervised diagnostic and fixed-data ablation using a DINO-based visual representation."""
import argparse,hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .empirical import ci
from .visual_dynamics import build,decode,UPSTREAM
DINO="facebook/dinov2-small"
REV="ed25f3a31f01632728cabb09d1542f84ab7b0056"
CONDITIONS=("clean","dark","occlusion","gaussian")
MODES=("blind","absolute","effect")
SCOPES=("both","push_only")
SEEDS=(11,22,33);HORIZONS=(1,2,4);EPOCHS=40
CENTER=np.array([1.3,.75,.5],dtype=np.float32);SCALE=.2
WEIGHTS={
"context1-seed11":"89b7467d942d53134e79bfa94118cec92430521cf2186b91f2460f3ec06e8b8c",
"context1-seed22":"52e5e063487af07e7dc2c1fa2423cab5bd5a7344934e4d2d5dc1d7e1db9e770d",
"context1-seed33":"2a66d8eeea6722be3e73e384a6c9ab17b991351da4db83a0abc2943868923575",
"context3-seed11":"2ba1133281544c8bb56d9f2a33cfdc58d2f2da106d3645927e388a6662c2af33",
"context3-seed22":"3dca0abc1e30f71f51f501dea116a61654b1a31d6297e52609da50ee97b23d19",
"context3-seed33":"d52f7be25b598c1c2487881f9b949930783d2832f3e64fd45025572a54729e80"}
PROBES={
"context1-seed11":"b5496241b7f6bb922912bd5229d5ba0ee97904da789b057f1d7a06d9db01b678",
"context1-seed22":"d7248af1330e86fb001c701d0564b5d65c0fa717b1ca6255da0ab621690d0271",
"context1-seed33":"92919d35edf172254bdbbca25424955fb9895c8070242d721514a7cf0daa8b25",
"context3-seed11":"ec969bf538e2aa66d9ead763f0df0321ecec1123d3bb36df5806ddb647e3cfaf",
"context3-seed22":"96a0e0f055c05165947a8820d956076cfca086c6501e48a2140ff5c446ee550c",
"context3-seed33":"1570017a000d9d3991ed67909f0327bed4ce24db88f30294a39b4be6d179bf2e"}
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".tmp");t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def save(p,**d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".tmp")
    with t.open("wb") as f:np.savez_compressed(f,**d)
    os.replace(t,p)
def read(p):
    if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]:raise RuntimeError(f"Invalid physical shard {p}")
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def verify_v7(root):
    if sha(root/"contract.json")!="717899b4429e276ca62cc5eff2be9709d67c293c8e4cae8506eea4c78f409cc0":raise RuntimeError("Wrong V7 contract")
    for name,h in WEIGHTS.items():
        if sha(root/name/"best.pt")!=h or sha(root/"evaluation"/(name+"-probe.npz"))!=PROBES[name]:raise RuntimeError("Wrong original V7 bytes")
def device():
    if not torch.cuda.is_available():raise RuntimeError("Use a GPU for frozen DINO and V7 inference")
    return torch.device("cuda:0")
def input_rows(root):
    m=json.loads((root/"manifest.json").read_text());c=json.loads((root/"complete.json").read_text())
    if m["protocol"]!="matched-interventions-v8" or c["manifest_sha"]!=sha(root/"manifest.json") or c["contexts"]!=640:raise RuntimeError("Incomplete V8 physical data")
    rows=[];fields={k:[] for k in ("images","past_actions","actions","positions","support","goal","utility","success")}
    for ti,task in enumerate(m["tasks"]):
        for split,(start,n) in m["design"].items():
            for seed in range(start+ti*10000,start+ti*10000+n):
                p=root/task/split/f"{seed}.npz";d=read(p)
                if d["past"].shape!=(3,128,128,3) or d["past"].dtype!=np.uint8 or d["actions"].shape!=(4,56,4):raise RuntimeError("Wrong episode shape")
                np.testing.assert_array_equal(d["actions"][:,24:],d["commands"])
                np.testing.assert_array_equal(d["raw"][:,:25],np.broadcast_to(d["raw"][0:1,:25],d["raw"][:,:25].shape))
                pos=d["raw"][:,[32,40,56],3:6];support=d["support"][:,-1]
                distance=np.linalg.norm(pos[:,-1,:2]-d["goal"],axis=1)
                ok=np.isfinite(d["friction"][:,-1])&np.all(abs(pos[:,-1,:2]-d["table_center"])<=d["table_size"],axis=-1)
                np.testing.assert_array_equal(ok,support)
                values=(d["past"],d["actions"][0,8:24].reshape(-1),d["commands"].reshape(4,-1),pos,support,d["goal"],
                        np.maximum(0,1-distance/.2)*support,(distance<=.03)&support)
                for k,v in zip(fields,values):fields[k].append(v)
                rows.append(dict(task=task,split=split,seed=seed,physical_sha=sha(p)))
    return rows,{k:np.stack(v) for k,v in fields.items()}
def image_tensor(images,condition,seeds,dev):
    x=torch.from_numpy(np.ascontiguousarray(images)).to(dev).permute(0,1,4,2,3).float()/255
    if condition=="dark":x*=.4
    elif condition=="occlusion":x[:,:,:,48:80,48:80]=.5
    elif condition=="gaussian":
        for i,s in enumerate(seeds):
            rng=np.random.default_rng(np.random.SeedSequence([20261126,int(s),83]))
            x[i]=(x[i]+torch.from_numpy(rng.normal(0,.03,tuple(x[i].shape)).astype(np.float32)).to(dev)).clamp(0,1)
    return x
@torch.no_grad()
def dino_features(model,images,rows,condition,dev):
    out=[]
    mean=torch.tensor([.485,.456,.406],device=dev)[None,:,None,None];std=torch.tensor([.229,.224,.225],device=dev)[None,:,None,None]
    for i in range(0,len(rows),8):
        x=image_tensor(images[i:i+8],condition,[r["seed"] for r in rows[i:i+8]],dev).flatten(0,1)
        x=F.interpolate(x,size=(224,224),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
        z=model(pixel_values=(x-mean)/std).last_hidden_state[:,1:]
        if z.shape[1:]!=(256,384):raise RuntimeError(f"Unexpected DINO shape {z.shape}")
        z=F.adaptive_avg_pool2d(z.transpose(1,2).reshape(len(z),384,16,16),(2,2)).flatten(1)
        out.append(z.reshape(-1,3,1536).cpu().numpy())
    z=np.concatenate(out).astype(np.float32)
    if not np.isfinite(z).all():raise RuntimeError("Nonfinite DINO features")
    return z
def prepare(root,out,cache):
    from huggingface_hub import snapshot_download
    from transformers import Dinov2Model
    import importlib.metadata as md
    dev=device();out.mkdir(parents=True,exist_ok=True)
    if (out/"complete.json").exists():
        c=json.loads((out/"complete.json").read_text())
        if c["physical_manifest_sha"]!=sha(root/"manifest.json") or any(sha(out/n)!=h for n,h in c["files"].items()):raise RuntimeError("Prepared data mismatch")
        print("Verified cached visual features",flush=True);return
    local=Path(snapshot_download(DINO,revision=REV,cache_dir=cache,allow_patterns=["config.json","model.safetensors"]))
    model=Dinov2Model.from_pretrained(local,use_safetensors=True,local_files_only=True).to(dev).eval()
    rows,d=input_rows(root);write(out/"rows.json",rows);save(out/"data.npz",**d)
    for condition in CONDITIONS:
        z=dino_features(model,d["images"],rows,condition,dev);save(out/(condition+".npz"),features=z)
        print("Official frozen DINOv2 features:",condition,z.shape,flush=True)
    files=["rows.json","data.npz",*(c+".npz" for c in CONDITIONS)]
    write(out/"complete.json",dict(status="actual_v8_frozen_features",physical_manifest_sha=sha(root/"manifest.json"),episodes=len(rows),
        dino=DINO,revision=REV,model_sha=sha(local/"model.safetensors"),config_sha=sha(local/"config.json"),
        versions={n:md.version(n) for n in ("torch","numpy","transformers","huggingface-hub","safetensors")},
        files={n:sha(out/n) for n in files},note="Official frozen spatial DINOv2 patch features; supervised diagnostic, not DINO-WM."))
def load_data(root):
    r=json.loads((root/"complete.json").read_text())
    if r["episodes"]!=640 or any(sha(root/n)!=h for n,h in r["files"].items()):raise RuntimeError("Prepared input mismatch")
    with np.load(root/"data.npz",allow_pickle=False) as z:d={k:z[k] for k in z.files}
    rows=json.loads((root/"rows.json").read_text())
    return rows,d
def context_features(z,past):
    return np.concatenate([z[:,2],z[:,1]-z[:,0],z[:,2]-z[:,1],past],axis=1).astype(np.float32)
def features(root,d,condition):
    with np.load(root/(condition+".npz"),allow_pickle=False) as z:return context_features(z["features"],d["past_actions"])
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.context=nn.Sequential(nn.Linear(4672,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.action=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,10))
    def forward(self,x,a,mode):
        if mode=="blind":a=torch.zeros_like(a)
        z=self.context(x)[:,None].expand(-1,a.shape[1],-1)
        p=self.head(torch.cat([z,self.action(a)],dim=-1))
        return p[...,:9].reshape(*p.shape[:2],3,3),p[...,9]
def objective(pred,logits,y,s,mode):
    delta=pred-y;absolute=delta.square().mean();effect=(delta-delta.mean(1,keepdim=True)).square().mean()
    pos=(absolute+4*effect)/5 if mode=="effect" else absolute
    return pos+F.binary_cross_entropy_with_logits(logits,s)
def model_contract(data):
    return dict(protocol="v8-supervised-branch-effects",features_sha=sha(data/"complete.json"),code_sha=sha(Path(__file__)),
                modes=list(MODES),scopes=list(SCOPES),seeds=list(SEEDS),epochs=EPOCHS,torch=str(torch.__version__),
                architecture="shared context/action MLP; same support BCE; effect weight=4, absolute weight=1 normalized")
def ids(rows,split,scope="both"):
    return np.array([i for i,r in enumerate(rows) if r["split"]==split and (scope=="both" or r["task"]=="FetchPush-v4")],dtype=int)
def fit(data,out,limit):
    dev=device();rows,d=load_data(data);x=torch.tensor(features(data,d,"clean"),device=dev)
    a=torch.tensor(d["actions"],dtype=torch.float32,device=dev);y=torch.tensor((d["positions"]-CENTER)/SCALE,dtype=torch.float32,device=dev)
    s=torch.tensor(d["support"],dtype=torch.float32,device=dev)
    out.mkdir(parents=True,exist_ok=True);cp=out/"contract.json";c=model_contract(data)
    if cp.exists() and json.loads(cp.read_text())!=c:raise RuntimeError("Different fit contract")
    if not cp.exists():write(cp,c)
    remain=limit
    for scope in SCOPES:
        tr=ids(rows,"train",scope);va=ids(rows,"validation",scope)
        if len(tr)!=(256 if scope=="both" else 128) or len(va)!=(64 if scope=="both" else 32):raise RuntimeError("Split count")
        for mode in MODES:
            for seed in SEEDS:
                dest=out/f"{scope}-{mode}-{seed}";p=dest/"weights.pt";r=dest/"complete.json"
                if r.exists():
                    mark=json.loads(r.read_text())
                    if mark["weights_sha"]!=sha(p) or mark["contract_sha"]!=sha(cp):raise RuntimeError("Invalid model receipt")
                    continue
                if remain<=0:return
                torch.manual_seed(seed);model=Net().to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
                best=None;lossbest=float("inf");logs=[]
                for epoch in range(EPOCHS):
                    model.train();rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]));order=rng.permutation(tr);ls=[]
                    for j in range(0,len(order),32):
                        b=order[j:j+32];pred,logit=model(x[b],a[b],mode);loss=objective(pred,logit,y[b],s[b],mode)
                        if not torch.isfinite(loss):raise RuntimeError("Nonfinite training")
                        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();ls.append(float(loss.detach()))
                    model.eval()
                    with torch.no_grad():
                        pred,logit=model(x[va],a[va],mode)
                        v=float((pred-y[va]).square().mean()+(logit.sigmoid()-s[va]).square().mean())
                    if not np.isfinite(v):raise RuntimeError("Nonfinite validation")
                    logs.append(dict(epoch=epoch+1,train=float(np.mean(ls)),validation=v))
                    if v<lossbest:lossbest=v;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                dest.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".tmp");torch.save(best,t);os.replace(t,p)
                write(dest/"learning.json",logs);write(r,dict(weights_sha=sha(p),contract_sha=sha(cp),epochs=EPOCHS,best_validation=lossbest))
                remain-=1;print("Frozen fit",scope,mode,seed,lossbest,flush=True)
    write(out/"complete.json",dict(status="all_v8_fits_complete",runs=18,contract_sha=sha(cp)))
def outcomes(pred,prob,truth,goal,utility,success):
    # pred/truth: [N,4,3 horizons,3 coordinates]. All metrics per context.
    err=np.linalg.norm(pred-truth,axis=-1).mean(1)
    pairs=np.triu_indices(4,1)
    dif=pred[:,pairs[0]]-pred[:,pairs[1]];actual=truth[:,pairs[0]]-truth[:,pairs[1]]
    effect=np.sqrt(np.mean(np.sum((dif-actual)**2,axis=-1),axis=1))
    separation=np.max(np.linalg.norm(actual,axis=-1),axis=1)
    score=np.maximum(0,1-np.linalg.norm(pred[:,:,-1,:2]-goal[:,None,:],axis=-1)/.2)*prob
    choice=score.argmax(1);ix=np.arange(len(pred));value=utility[ix,choice]
    return dict(position_error_m=err,effect_rmse_m=effect,true_max_separation_m=separation,
                choice=choice,utility=value,success=success[ix,choice],regret=utility.max(1)-value)
def records_for(rows,indices,d,pred,prob,scope,mode,seed,cond):
    v=outcomes(pred,prob,d["positions"][indices],d["goal"][indices],d["utility"][indices],d["success"][indices]);out=[]
    for j,i in enumerate(indices):
        for k,h in enumerate(HORIZONS):
            out.append(dict(**{f:rows[i][f] for f in ("task","split","seed")},model_seed=seed,scope=scope,mode=mode,condition=cond,horizon=h,
                position_error_m=float(v["position_error_m"][j,k]),effect_rmse_m=float(v["effect_rmse_m"][j,k]),true_max_separation_m=float(v["true_max_separation_m"][j,k]),
                utility=float(v["utility"][j]),success=float(v["success"][j]),regret=float(v["regret"][j]),chosen=int(v["choice"][j]),
                predicted_positions_m=pred[j,:,k].tolist(),actual_positions_m=d["positions"][i,:,k].tolist(),
                predicted_support=prob[j].tolist(),actual_support=d["support"][i].astype(int).tolist(),
                actual_branch_utility=d["utility"][i].tolist(),goal_m=d["goal"][i].tolist()))
    return out
@torch.no_grad()
def v7_predictions(model,ctx,images,actions,past,condition,seeds,probe,dev):
    results=[]
    for i in range(0,len(images),8):
        x=image_tensor(images[i:i+8],condition,seeds[i:i+8],dev)*2-1
        z=model.encode({"pixels":x})["emb"]
        n=len(z);z=z[:,None].expand(-1,4,-1,-1).reshape(n*4,3,128)
        a=np.concatenate([np.broadcast_to(past[i:i+n,None],(n,4,64)),actions[i:i+n]],axis=-1).reshape(n*4,6,32)
        a=torch.tensor(a,dtype=torch.float32,device=dev);pred=[]
        for step in range(4):
            t=2+step
            z=torch.cat([z,model.predict(z[:,-ctx:],model.action_encoder(a[:,t-ctx+1:t+1]))[:,-1:]],dim=1)
            if step+1 in HORIZONS:
                p=decode(z[:,-1].cpu().numpy(),probe["mean"],probe["scale"],probe["beta"])
                pred.append(p.reshape(n,4,3))
        results.append(np.stack(pred,axis=2))
    return np.concatenate(results)
def evaluate(data,out,v7,upstream):
    dev=device();rows,d=load_data(data);verify_v7(v7)
    cp=out/"contract.json";done=json.loads((out/"complete.json").read_text())
    if done["runs"]!=18 or done["contract_sha"]!=sha(cp) or json.loads(cp.read_text())!=model_contract(data):raise RuntimeError("Missing frozen fits")
    test=np.array([i for i,r in enumerate(rows) if r["split"] not in ("train","validation")]);assert len(test)==320
    ev=out/"evaluation";ev.mkdir(exist_ok=True);records=[]
    for cond in CONDITIONS:
        x=torch.tensor(features(data,d,cond)[test],device=dev);a=torch.tensor(d["actions"][test],dtype=torch.float32,device=dev)
        for scope in SCOPES:
            for mode in MODES:
                for seed in SEEDS:
                    dest=out/f"{scope}-{mode}-{seed}";p=dest/"weights.pt";mark=json.loads((dest/"complete.json").read_text())
                    if sha(p)!=mark["weights_sha"]:raise RuntimeError("Bad fit")
                    model=Net().to(dev);model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True);model.eval()
                    with torch.no_grad():pred,logit=model(x,a,mode)
                    records.extend(records_for(rows,test,d,pred.cpu().numpy()*SCALE+CENTER,logit.sigmoid().cpu().numpy(),scope,mode,seed,cond))
        for ctx in (1,3):
            for seed in SEEDS:
                name=f"context{ctx}-seed{seed}";model,_=build(upstream,ctx);model.load_state_dict(torch.load(v7/name/"best.pt",map_location="cpu",weights_only=True),strict=True);model.to(dev).eval()
                with np.load(v7/"evaluation"/(name+"-probe.npz"),allow_pickle=False) as z:probe={k:z[k] for k in z.files}
                pred=v7_predictions(model,ctx,d["images"][test],d["actions"][test],d["past_actions"][test],cond,[rows[i]["seed"] for i in test],probe,dev)
                # Rank V7 candidates by position; the model has no support head.
                records.extend(records_for(rows,test,d,pred,np.ones((len(test),4)),f"v7_context{ctx}","frozen",seed,cond))
        print("Completed actual held-out branch evaluation",cond,flush=True)
    expected=24*320*4*3
    key=lambda r:tuple(r[k] for k in ("task","split","seed","model_seed","scope","mode","condition","horizon"))
    if len(records)!=expected or len({key(r) for r in records})!=expected:raise RuntimeError("Coverage")
    metrics=("position_error_m","effect_rmse_m","true_max_separation_m","utility","success","regret")
    grouped={}
    for r in records:
        vals=np.array([r[k] for k in metrics]);assert np.isfinite(vals).all()
        k=tuple(r[k] for k in ("scope","mode","task","split","condition","horizon"))
        grouped.setdefault(k,{}).setdefault(r["seed"],[]).append(vals)
    arrays={}
    for k,g in grouped.items():
        if len(g)!=32 or any(len(v)!=3 for v in g.values()):raise RuntimeError("Missing context/seed")
        arrays[k]=np.stack([np.mean(g[i],0) for i in sorted(g)])
    summary={"/".join(map(str,k)):{n:ci(v[:,i]) for i,n in enumerate(metrics)} for k,v in arrays.items()}
    paired={}
    for k,v in arrays.items():
        if k[1]!="effect":continue
        other=arrays[(k[0],"absolute",*k[2:])]
        paired["/".join(map(str,k))]={n:ci((v-other)[:,i]) for i,n in enumerate(metrics)}
    # Prespecified co-primary contrasts: clean joint OOD, both tasks, final horizon,
    # stratified context bootstrap, average the three fixed training seeds first.
    rng=np.random.default_rng(20261126);primary={}
    for metric in ("effect_rmse_m","regret"):
        j=metrics.index(metric);diff=[]
        for task in ("FetchPush-v4","FetchSlide-v4"):
            k=("both","effect",task,"joint","clean",4)
            diff.append((arrays[k]-arrays[("both","absolute",*k[2:])])[:,j])
        draws=np.mean([d[rng.integers(len(d),size=(5000,len(d)))].mean(1) for d in diff],axis=0)
        primary[metric]=dict(mean=float(np.mean([d.mean() for d in diff])),lo=float(np.quantile(draws,.025)),hi=float(np.quantile(draws,.975)))
    primary["passes_both_co_primary"]=all(primary[k]["hi"]<0 for k in ("effect_rmse_m","regret"))
    primary["interpretation"]="Negative effect-minus-absolute is better; both pointwise 95% upper bounds must be below zero for this prespecified joint claim."
    write(ev/"records.json",records);write(ev/"summary.json",summary);write(ev/"effect_minus_absolute.json",paired);write(ev/"primary.json",primary)
    write(ev/"complete.json",dict(status="actual_branch_outcome_evaluation_complete",records=expected,records_sha=sha(ev/"records.json"),contract_sha=sha(cp),
        note="Actual executed candidate outcomes; no new online policy deployment. Pointwise paired context intervals average fixed training seeds. Utility/regret repeat across horizon rows and refer to final horizon selection only."))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--stage",choices=("prepare","fit","evaluate"),required=True)
    ap.add_argument("--data",type=Path,required=True);ap.add_argument("--physical",type=Path);ap.add_argument("--out",type=Path)
    ap.add_argument("--cache",type=Path);ap.add_argument("--v7",type=Path);ap.add_argument("--upstream",type=Path);ap.add_argument("--limit",type=int,default=3)
    a=ap.parse_args()
    if a.stage=="prepare":
        if not a.physical or not a.cache:ap.error("Physical and cache required")
        prepare(a.physical,a.data,a.cache)
    elif a.stage=="fit":
        if not a.out or a.limit<1:ap.error("Output and positive limit required")
        fit(a.data,a.out,a.limit)
    else:
        if not a.out or not a.v7 or not a.upstream:ap.error("Output, original V7 and upstream required")
        evaluate(a.data,a.out,a.v7,a.upstream)
if __name__=="__main__":main()
