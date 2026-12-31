"""Evaluate an RGB prediction adapter built from pinned LeWM JEPA, predictor and SIGReg components. Fit on training trajectories and condition held-out forecasts on recorded actions."""
import argparse,hashlib,importlib.util,json,os,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .empirical import ci

UPSTREAM="8edfeb336732b5f3ce7b8b210d0ba370a09e2cac"
SEEDS=(11,22,33);CONTEXTS=(1,3);EPOCHS=8;BATCH=48;D=128
HORIZONS=(1,2,4,8);ANCHORS=(2,4,6)
CONDITIONS=("clean","dark","occlusion","gaussian")
MODES=("recorded_actions","permuted_future_actions","persistence","encoded_target_diagnostic")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".tmp");t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def load(p):
    if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]:raise RuntimeError(f"Invalid shard {p}")
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def prepare(root,rgb,dest):
    m=json.loads((root/"manifest.json").read_text());rm=json.loads((rgb/"manifest.json").read_text())
    c=json.loads((root/"complete.json").read_text());rc=json.loads((rgb/"complete.json").read_text())
    ds=sha(root/"manifest.json");rs=sha(rgb/"manifest.json")
    if m["protocol"]!="continuous-fetch-v6" or c["manifest_sha"]!=ds or rc["manifest_sha"]!=rs or rm["physical_manifest_sha"]!=ds or rc["episodes"]!=2560 or rc["frames"]!=38400:raise RuntimeError("Incomplete V6 source")
    dest.mkdir(parents=True,exist_ok=True);p=dest/"complete.json"
    if p.exists():
        old=json.loads(p.read_text())
        if old["physical_manifest_sha"]==ds and old["rgb_manifest_sha"]==rs and all(sha(dest/n)==h for n,h in old["files"].items()):
            print("Verified prepared visual dataset",flush=True);return
        raise RuntimeError("Prepared data contract differs")
    rows=[]
    for ti,task in enumerate(m["tasks"]):
        for split,(start,n) in m["design"].items():
            for seed in range(start+10000*ti,start+10000*ti+n):rows.append(dict(task=task,split=split,seed=seed))
    N=len(rows)
    if N!=1600:raise RuntimeError(f"Unexpected episode count {N}")
    images=np.lib.format.open_memmap(dest/"images.npy",mode="w+",dtype=np.uint8,shape=(N,15,128,128,3))
    actions=np.lib.format.open_memmap(dest/"actions.npy",mode="w+",dtype=np.float32,shape=(N,14,32))
    positions=np.lib.format.open_memmap(dest/"positions.npy",mode="w+",dtype=np.float32,shape=(N,15,3))
    for i,row in enumerate(rows):
        rel=Path(row["task"])/row["split"]/f'{row["seed"]}-random.npz';p=root/rel;rp=rgb/rel
        d=load(p);r=load(rp)["rgb"]
        if json.loads(rp.with_suffix(".json").read_text())["physical_sha"]!=sha(p):raise RuntimeError("RGB/physical source mismatch")
        if r.shape!=(15,128,128,3) or r.dtype!=np.uint8 or d["actions"].shape!=(112,4) or not np.isfinite(d["actions"]).all():raise RuntimeError("Bad sequence")
        images[i]=r;actions[i]=d["actions"].reshape(14,32);positions[i]=d["raw"][np.asarray(m["frame_steps"]),3:6]
        row.update(physical_sha=sha(p),rgb_sha=sha(rp))
        if (i+1)%128==0:print("Prepared real sequences",i+1,"/",N,flush=True)
    for arr in (images,actions,positions):arr.flush()
    del images,actions,positions
    write(dest/"rows.json",rows)
    write(dest/"complete.json",dict(protocol="v7-visual-factual",physical_manifest_sha=ds,rgb_manifest_sha=rs,episodes=N,frames=N*15,
         files={n:sha(dest/n) for n in ("images.npy","actions.npy","positions.npy","rows.json")}))
def upstream(path):
    head=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    if head!=UPSTREAM or subprocess.check_output(["git","-C",str(path),"status","--porcelain","--untracked-files=no"],text=True).strip():raise RuntimeError("Wrong upstream source")
    result=[]
    for name in ("jepa","module"):
        spec=importlib.util.spec_from_file_location("we_upstream_"+name,path/(name+".py"));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);result.append(mod)
    return result
class Encoder(nn.Module):
    """Small trainable ViT, PyTorch-native, no pretrained data or frozen features."""
    def __init__(self):
        super().__init__();self.patch=nn.Conv2d(3,D,16,stride=16);self.cls=nn.Parameter(torch.zeros(1,1,D));self.pos=nn.Parameter(torch.randn(1,65,D)*.02)
        self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(D,4,4*D,dropout=0.,batch_first=True,norm_first=True),num_layers=4,norm=nn.LayerNorm(D),enable_nested_tensor=False)
    def forward(self,pixels,interpolate_pos_encoding=True):
        x=self.patch(pixels).flatten(2).transpose(1,2)
        x=torch.cat([self.cls.expand(len(x),-1,-1),x],1)+self.pos
        return SimpleNamespace(last_hidden_state=self.net(x))
def build(path,context):
    j,m=upstream(path)
    model=j.JEPA(Encoder(),m.ARPredictor(num_frames=context,depth=2,heads=4,mlp_dim=512,input_dim=D,hidden_dim=D,output_dim=D,dim_head=32),
        m.Embedder(input_dim=32,smoothed_dim=32,emb_dim=D),m.MLP(D,256,D),m.MLP(D,256,D))
    return model,m.SIGReg(num_proj=128)
def pixels(x,device):
    return torch.from_numpy(np.ascontiguousarray(x)).to(device).permute(0,1,4,2,3).float()/127.5-1
class Data:
    def __init__(self,root):
        self.rows=json.loads((root/"rows.json").read_text())
        self.images=np.load(root/"images.npy",mmap_mode="r");self.actions=np.load(root/"actions.npy",mmap_mode="r");self.positions=np.load(root/"positions.npy",mmap_mode="r")
    def ids(self,split,task=None):
        return [i for i,r in enumerate(self.rows) if r["split"]==split and (task is None or r["task"]==task)]
class Windows(Dataset):
    def __init__(self,data,split):
        self.data=data;self.index=[(i,t) for i in data.ids(split) for t in range(2,14,2)]
    def __len__(self):return len(self.index)
    def __getitem__(self,j):
        i,t=self.index[j];return np.array(self.data.images[i,t-2:t+2]),np.array(self.data.actions[i,t-2:t+1])
def objective(model,reg,im,act,ctx,device):
    im=im.to(device).permute(0,1,4,2,3).float()/127.5-1;act=act.to(device)
    z=model.encode({"pixels":im})["emb"]
    p=model.predict(z[:,3-ctx:3],model.action_encoder(act[:,3-ctx:3]))[:,-1]
    pred=(p-z[:,3]).square().mean();sig=reg(z.transpose(0,1))
    return pred+.1*sig,pred,sig
def atomic_torch(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".tmp");torch.save(obj,t);os.replace(t,p)
def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def device():
    if not torch.cuda.is_available():raise RuntimeError("GPU required for visual training/evaluation")
    return torch.device("cuda:0")
def contract(data,src):
    c=json.loads((data/"complete.json").read_text())
    if c["protocol"]!="v7-visual-factual" or not all(sha(data/n)==h for n,h in c["files"].items()):raise RuntimeError("Prepared input hashes")
    return dict(data_sha=sha(data/"complete.json"),code_sha=sha(Path(__file__)),upstream=UPSTREAM,
        source_sha={n:sha(src/n) for n in ("jepa.py","module.py")},seeds=list(SEEDS),contexts=list(CONTEXTS),epochs=EPOCHS,batch=BATCH,
        torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name(0),
        config="128px/16patch,4-layer ViT width128; upstream 2-layer predictor, 128 SIGReg projections, final-anchor target; AdamW 3e-4")
def fit(data,src,out,limit):
    dev=device();c=contract(data,src);out.mkdir(parents=True,exist_ok=True);cp=out/"contract.json"
    if cp.exists() and json.loads(cp.read_text())!=c:raise RuntimeError("Changed training contract")
    if not cp.exists():write(cp,c)
    d=Data(data);tr=Windows(d,"train");va=Windows(d,"validation")
    if len(tr)!=6144 or len(va)!=1536:raise RuntimeError("Unexpected train/validation windows")
    remaining=limit
    for ctx in CONTEXTS:
        for seed in SEEDS:
            dest=out/f"context{ctx}-seed{seed}";last=dest/"last.pt";bestfile=dest/"best.pt";mark=dest/"complete.json"
            if mark.exists():
                r=json.loads(mark.read_text())
                if sha(bestfile)!=r["weights_sha"] or sha(cp)!=r["contract_sha"]:raise RuntimeError("Frozen weights changed")
                continue
            if remaining<=0:return
            torch.manual_seed(seed);model,reg=build(src,ctx);model.to(dev);reg.to(dev)
            opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
            logs=[];best=None;best_loss=float("inf")
            if last.exists():
                state=torch.load(last,map_location="cpu",weights_only=True)
                if state["contract_sha"]!=sha(cp):raise RuntimeError("Checkpoint contract")
                model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"]);logs=state["logs"];best=state["best"];best_loss=state["best_loss"]
            for e in range(len(logs),EPOCHS):
                if remaining<=0:return
                torch.manual_seed(seed*1000+e);model.train()
                loader=DataLoader(tr,batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed*1000+e),num_workers=0)
                sums=np.zeros(3);n=0
                for im,act in loader:
                    opt.zero_grad(set_to_none=True);loss,p,s=objective(model,reg,im,act,ctx,dev)
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                    loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                    sums+=np.asarray([loss.item(),p.item(),s.item()])*len(im);n+=len(im)
                model.eval();vals=np.zeros(3);nv=0;torch.manual_seed(777)
                with torch.no_grad():
                    for im,act in DataLoader(va,batch_size=BATCH,shuffle=False,num_workers=0):
                        l,p,s=objective(model,reg,im,act,ctx,dev);vals+=np.asarray([l.item(),p.item(),s.item()])*len(im);nv+=len(im)
                if not np.isfinite(vals).all():raise RuntimeError("Nonfinite validation")
                row=dict(epoch=e+1,train=(sums/n).tolist(),validation=(vals/nv).tolist());logs.append(row)
                if vals[0]/nv<best_loss:best_loss=float(vals[0]/nv);best=cpu_state(model)
                atomic_torch(last,dict(contract_sha=sha(cp),model=cpu_state(model),optimizer=opt.state_dict(),logs=logs,best=best,best_loss=best_loss))
                write(dest/"learning.json",logs);remaining-=1
                print("Training",ctx,seed,json.dumps(row),flush=True)
            atomic_torch(bestfile,best);write(mark,dict(contract_sha=sha(cp),weights_sha=sha(bestfile),epochs=EPOCHS,validation_loss=best_loss))
    write(out/"complete.json",dict(status="six_frozen_visual_models",contract_sha=sha(cp),runs=6,epochs_per_run=EPOCHS))
@torch.no_grad()
def encode(model,d,ids,dev,condition="clean"):
    out=[]
    for start in range(0,len(ids),8):
        ix=ids[start:start+8];x=pixels(np.array(d.images[ix]),dev)
        if condition=="dark":x=(x+1)*.4-1
        elif condition=="occlusion":x[:,:,:,48:80,48:80]=0
        elif condition=="gaussian":
            for i,j in enumerate(ix):
                rng=np.random.default_rng(20261126+j);noise=rng.normal(0,.06,tuple(x[i].shape)).astype(np.float32)
                x[i]=(x[i]+torch.from_numpy(noise).to(dev)).clamp(-1,1)
        z=model.encode({"pixels":x})["emb"].detach().cpu().numpy()
        out.append(z)
    return np.concatenate(out)
def probe_fit(z,y,v,vy):
    z=z.reshape(-1,D).astype(np.float64);v=v.reshape(-1,D).astype(np.float64);y=y.reshape(-1,3);vy=vy.reshape(-1,3)
    mu=z.mean(0);sd=z.std(0);scale=np.maximum(sd,1e-4)
    x=np.c_[np.ones(len(z)),(z-mu)/scale];vv=np.c_[np.ones(len(v)),(v-mu)/scale]
    gram=x.T@x;rhs=x.T@y;best=None
    for lam in (.1,1.,10.,100.):
        penalty=np.eye(D+1)*lam;penalty[0,0]=0
        beta=np.linalg.solve(gram+penalty,rhs);loss=np.mean((vv@beta-vy)**2)
        if best is None or loss<best[0]:best=(float(loss),lam,beta)
    return mu,scale,best,sd
def decode(z,mu,scale,beta):
    return np.c_[np.ones(len(z)),(z-mu)/scale]@beta
@torch.no_grad()
def forecast(model,z,a,anchor,ctx,dev):
    zz=torch.as_tensor(z[:,anchor-ctx+1:anchor+1],device=dev)
    act=torch.as_tensor(a,device=dev);result={}
    for step in range(1,max(HORIZONS)+1):
        t=anchor+step-1
        zz=torch.cat([zz,model.predict(zz[:,-ctx:],model.action_encoder(act[:,t-ctx+1:t+1]))[:,-1:]],dim=1)
        if step in HORIZONS:result[step]=zz[:,-1].cpu().numpy()
    return result
def evaluate(data,src,out):
    dev=device();d=Data(data);cp=out/"contract.json";c=json.loads(cp.read_text())
    if c!=contract(data,src) or not (out/"complete.json").exists():raise RuntimeError("All six frozen fits required in same environment")
    ev=out/"evaluation";ev.mkdir(exist_ok=True);allrecords=[]
    train=d.ids("train");val=d.ids("validation");tasks=sorted({r["task"] for r in d.rows});splits=("id","mass","friction","joint","noisy_joint")
    for ctx in CONTEXTS:
        for seed in SEEDS:
            dest=out/f"context{ctx}-seed{seed}";weights=dest/"best.pt";mark=json.loads((dest/"complete.json").read_text())
            if sha(weights)!=mark["weights_sha"] or mark["contract_sha"]!=sha(cp):raise RuntimeError("Weights mismatch")
            result=ev/f"context{ctx}-seed{seed}.json";receipt=result.with_suffix(".receipt.json")
            if result.exists() and receipt.exists():
                r=json.loads(receipt.read_text())
                if r["weights_sha"]!=sha(weights) or r["result_sha"]!=sha(result) or r["contract_sha"]!=sha(cp):raise RuntimeError("Evaluation checkpoint changed")
                allrecords.extend(json.loads(result.read_text())["records"]);continue
            model,_=build(src,ctx);model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True);model.to(dev).eval()
            ztr=encode(model,d,train,dev);zva=encode(model,d,val,dev)
            mu,scale,best,sd=probe_fit(ztr,d.positions[train],zva,d.positions[val])
            cov=np.cov(ztr.reshape(-1,D),rowvar=False);eig=np.maximum(np.linalg.eigvalsh(cov),0);p=eig/max(eig.sum(),1e-12);rank=float(np.exp(-(p*np.log(np.maximum(p,1e-30))).sum())) if eig.sum()>0 else 0.
            diagnostics=dict(mean_latent_std=float(sd.mean()),active_dimensions=int((sd>.01).sum()),effective_rank=rank,linear_probe_validation_mse=best[0],ridge=best[1])
            np.savez_compressed(ev/f"context{ctx}-seed{seed}-probe.npz",mean=mu,scale=scale,beta=best[2],std=sd)
            records=[]
            for task in tasks:
                for split in splits:
                    ids=d.ids(split,task);acts=np.array(d.actions[ids]);truth=encode(model,d,ids,dev);pos=np.array(d.positions[ids])
                    if len(ids)!=32:raise RuntimeError("Wrong held-out episode count")
                    for condition in CONDITIONS:
                        obs=truth if condition=="clean" else encode(model,d,ids,dev,condition)
                        acc={(h,mode):[] for h in HORIZONS for mode in MODES}
                        for anchor in ANCHORS:
                            wrong=acts.copy();wrong[:,anchor:]=np.roll(acts[:,anchor:],1,axis=0)
                            actual=forecast(model,obs,acts,anchor,ctx,dev);perm=forecast(model,obs,wrong,anchor,ctx,dev)
                            for h in HORIZONS:
                                for mode,z in (("recorded_actions",actual[h]),("permuted_future_actions",perm[h]),("persistence",obs[:,anchor]),("encoded_target_diagnostic",truth[:,anchor+h])):
                                    latent=np.mean(((z-truth[:,anchor+h])/scale)**2,axis=1)
                                    err=np.linalg.norm(decode(z,mu,scale,best[2])-pos[:,anchor+h],axis=1)
                                    acc[h,mode].append(np.stack([latent,err],1))
                        for (h,mode),values in acc.items():
                            for i,v in zip(ids,np.mean(values,0)):
                                records.append(dict(context=ctx,seed=seed,task=task,split=split,episode=d.rows[i]["seed"],condition=condition,horizon=h,mode=mode,latent_nmse=float(v[0]),position_error_m=float(v[1])))
                    print("Visual forecasts",ctx,seed,task,split,flush=True)
            if len(records)!=32*10*4*4*len(MODES) or not all(np.isfinite(r["latent_nmse"]) and np.isfinite(r["position_error_m"]) for r in records):raise RuntimeError("Incomplete forecast records")
            write(result,dict(diagnostics=diagnostics,records=records));write(receipt,dict(weights_sha=sha(weights),result_sha=sha(result),contract_sha=sha(cp)));allrecords.extend(records)
            del model;torch.cuda.empty_cache()
    expected=6*32*10*4*4*len(MODES)
    keys=[tuple(r[k] for k in ("context","seed","task","split","episode","condition","horizon","mode")) for r in allrecords]
    if len(keys)!=expected or len(set(keys))!=expected:raise RuntimeError("Forecast coverage")
    # Average fixed training seeds within each independent held-out episode.
    grouped={}
    for r in allrecords:
        key=tuple(r[k] for k in ("context","task","split","condition","horizon","mode"))
        grouped.setdefault(key,{}).setdefault(r["episode"],[]).append([r["latent_nmse"],r["position_error_m"]])
    summary={}
    for key,eps in grouped.items():
        if len(eps)!=32 or any(len(v)!=3 for v in eps.values()):raise RuntimeError("Missing seed/episode")
        x=np.stack([np.mean(eps[i],0) for i in sorted(eps)])
        summary["/".join(map(str,key))]={k:ci(x[:,i]) for i,k in enumerate(("latent_nmse","position_error_m"))}
    paired={}
    for key,eps in grouped.items():
        if key[-1]!="recorded_actions":continue
        for mode in ("persistence","permuted_future_actions"):
            other=grouped[key[:-1]+(mode,)]
            x=np.stack([np.mean(eps[i],0)-np.mean(other[i],0) for i in sorted(eps)])
            paired["/".join(map(str,key[:-1]+("recorded_minus_"+mode,)))]={k:ci(x[:,i]) for i,k in enumerate(("latent_nmse","position_error_m"))}
    context_contrast={}
    for key,eps in grouped.items():
        if key[0]!=3 or key[-1]!="recorded_actions":continue
        other=grouped[(1,)+key[1:]]
        if set(eps)!=set(other):raise RuntimeError("Context pairing mismatch")
        x=np.asarray([np.mean(eps[i],0)[1]-np.mean(other[i],0)[1] for i in sorted(eps)])
        context_contrast["/".join(map(str,key[1:]))]=ci(x)
    write(ev/"records.json",allrecords);write(ev/"summary.json",summary);write(ev/"paired.json",paired)
    write(ev/"context3_minus_context1_position_m.json",context_contrast)
    write(ev/"complete.json",dict(status="matched_visual_factual_forecasts_complete",records=len(allrecords),contract_sha=sha(cp),records_sha=sha(ev/"records.json"),
        note="Recorded actions known for forecasting, not policy deployment. Compact upstream-component adapter, not full LeWM. Latent NMSE uses each model's train scale. Position probe uses simulator labels only for post-training diagnostic. Pointwise episode intervals average fixed seeds. Image corruptions applied to context observations only."))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--stage",choices=("prepare","train","evaluate"),required=True)
    ap.add_argument("--data",type=Path,required=True,help="Prepared visual directory");ap.add_argument("--physical",type=Path);ap.add_argument("--rgb",type=Path);ap.add_argument("--upstream",type=Path);ap.add_argument("--out",type=Path);ap.add_argument("--max-new-epochs",type=int,default=4)
    a=ap.parse_args()
    if a.stage=="prepare":
        if not a.physical or not a.rgb:ap.error("Require physical/RGB sources")
        prepare(a.physical,a.rgb,a.data)
    else:
        if not a.upstream or not a.out or a.max_new_epochs<1:ap.error("Require pinned upstream and output")
        if a.stage=="train":fit(a.data,a.upstream,a.out,a.max_new_epochs)
        else:evaluate(a.data,a.upstream,a.out)
if __name__=="__main__":main()
