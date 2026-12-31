"""Train macro-action predictive baselines on training contexts and select checkpoints on validation contexts. Predict terminal position and table support for goal-based action selection."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(root,manifest,split):
    start,count,_=manifest["design"][split]
    rows=[]
    for seed in range(start,start+count):
        p=root/split/f"{seed}.npz"
        if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]: raise RuntimeError("Checksum mismatch")
        with np.load(p,allow_pickle=False) as d:
            # Use observed histories and quantized observations; exclude hidden parameters and oracle labels.
            q=d["q"][:,manifest["probes"]].astype(np.float32)*.002
            a=d["a"][:,manifest["probes"]].astype(np.float32)
            initial=q[:,:,0]
            # Align action t with resulting observation t+1.
            a=np.concatenate([np.zeros_like(a[:,:,:1]),a],axis=2)
            history=np.concatenate([q-initial[:,:,None],a],axis=-1)
            target=d["raw"][:,:,-1,3:6].astype(np.float32)-initial[:,0,None,3:6]
            support=d["supported"].astype(np.float32)
            rows.append((history,initial,target,support,d["utility"],d["success"],d["oracle"],d["classes"]))
    return tuple(np.stack(v) for v in zip(*rows))

class Predictor(nn.Module):
    def __init__(self,plans):
        super().__init__()
        self.register_buffer("plans",torch.as_tensor(plans,dtype=torch.float32))
        self.encoder=nn.GRU(10,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64+6+4,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,4))
    def forward(self,h,x,k):
        # Causal GRU: states after the observed prefix cannot influence output.
        z,_=self.encoder(h[:,:int(k.max().item())+1])
        z=z[torch.arange(len(h),device=h.device),k]
        c=torch.cat([z,x],dim=-1)
        p=self.plans[None].expand(len(h),-1,-1)
        y=self.head(torch.cat([c[:,None].expand(-1,len(self.plans),-1),p],dim=-1))
        return y[...,:3]*.2,y[...,3]

def examples(data,budgets,mode):
    h,x,y,s,*_=data
    C,W,P,T,F=h.shape
    h=h.reshape(C*W*P,T,F); x=x.reshape(C*W*P,6)
    y=np.repeat(y.reshape(C*W,*y.shape[2:]),P,axis=0)
    s=np.repeat(s.reshape(C*W,*s.shape[2:]),P,axis=0)
    if mode=="blind":
        # Match history model sample count and optimizer updates; initial-only input.
        indices=np.repeat(np.arange(len(h)),len(budgets)); k=np.zeros(len(indices),dtype=np.int64)
    else:
        indices=np.repeat(np.arange(len(h)),len(budgets)); k=np.tile(budgets,len(h))
    return TensorDataset(*(torch.from_numpy(v) for v in (h[indices],x[indices],k,y[indices],s[indices])))

def loss(model,batch,device):
    h,x,k,y,s=(v.to(device) for v in batch)
    pred,logit=model(h,x,k)
    return ((pred-y)/.2).square().mean()+nn.functional.binary_cross_entropy_with_logits(logit,s)

@torch.no_grad()
def score(model,data,manifest,mode,device):
    h,x,y,s,u,success,oracle,classes=data
    C,W,P,T,F=h.shape; G=u.shape[-1]; A=u.shape[-2]
    offsets=torch.tensor(manifest["offsets"],device=device,dtype=torch.float32)
    rows=[]
    for i,p in enumerate(manifest["probes"]):
        for j,k in enumerate(manifest["budgets"]):
            hist=torch.from_numpy(h[:,:,i].reshape(C*W,T,F)).to(device)
            pos=torch.from_numpy(x[:,:,i].reshape(C*W,6)).to(device)
            preds=[]; probs=[]
            for b in range(0,len(hist),128):
                v,logit=model(hist[b:b+128],pos[b:b+128],torch.full((len(hist[b:b+128]),),0 if mode=="blind" else k,device=device,dtype=torch.long))
                preds.append(v); probs.append(logit.sigmoid())
            pred=torch.cat(preds); prob=torch.cat(probs)
            dist=torch.linalg.vector_norm(pred[:,:,None,:2]-offsets,dim=-1)
            choice=(torch.clamp(1-dist/.2,min=0)*prob[:,:,None]).argmax(1).cpu().numpy().reshape(C,W,G)
            # Score selected actions using measured simulator utilities.
            ids=(np.arange(C)[:,None,None],np.arange(W)[None,:,None],choice,np.arange(G)[None,None,:])
            # Measure binary success for the action selected by continuous utility.
            # Comparison to binary Bayes optimum is a separate objective mismatch.
            actual=u[ids].mean(1); succ=success[ids].mean(1)
            xy=pred.cpu().numpy().reshape(C,W,A,3)
            mse=np.mean((xy-y)**2,axis=(1,2,3))
            brier=np.mean((prob.cpu().numpy().reshape(C,W,A)-s)**2,axis=(1,2))
            for c in range(C):
                for g in range(G):
                    rows.append(dict(context=c,probe=p,budget=k,goal=g,utility=float(actual[c,g]),
                                     success=float(succ[c,g]),privileged=float(oracle[c,i,j,0,0,g]),
                                     bayes=float(oracle[c,i,j,0,1,g]),evidence_gap=float(oracle[c,i,j,0,2,g]),
                                     model_gap=float(oracle[c,i,j,0,1,g]-actual[c,g]),
                                     endpoint_rmse_m=float(np.sqrt(mse[c])),support_brier=float(brier[c]),
                                     classes=int(classes[c,i,j])))
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True); ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=ap.parse_args(); root=args.data; out=args.out; out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((root/"manifest.json").read_text())
    if sha(root/"manifest.json")!=json.loads((root/"complete.json").read_text())["manifest_sha"]: raise RuntimeError("Manifest mismatch")
    if args.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; choose cpu explicitly")
    torch.set_num_threads(4); device=torch.device(args.device)
    # Train/validation are the only data opened before all checkpoints are selected.
    train=load(root,manifest,"train"); val=load(root,manifest,"validation")
    budgets=manifest["budgets"]
    for mode in ("blind","history"):
        for seed in (11,22,33):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model=Predictor(manifest["plans"]).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
            tr=DataLoader(examples(train,budgets,mode),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed))
            va=DataLoader(examples(val,budgets,mode),batch_size=128)
            best=float("inf"); logs=[]
            for epoch in range(30):
                model.train(); total=0.; n=0
                for batch in tr:
                    opt.zero_grad(); l=loss(model,batch,device); l.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                    total+=l.item()*len(batch[0]); n+=len(batch[0])
                model.eval()
                with torch.no_grad(): v=sum(loss(model,b,device).item()*len(b[0]) for b in va)/len(va.dataset)
                logs.append(dict(epoch=epoch,train=total/n,validation=v))
                if v<best:
                    best=v; torch.save(model.state_dict(),out/f"{mode}-{seed}.pt")
                print(mode,seed,epoch,round(total/n,5),round(v,5),flush=True)
            (out/f"{mode}-{seed}.json").write_text(json.dumps(logs,indent=2))
    # Final evaluation only after training/checkpoint selection ends.
    allrows=[]
    for split in ("id","mass","friction","joint"):
        data=load(root,manifest,split)
        for mode in ("blind","history"):
            for seed in (11,22,33):
                model=Predictor(manifest["plans"]).to(device)
                model.load_state_dict(torch.load(out/f"{mode}-{seed}.pt",map_location=device,weights_only=True)); model.eval()
                for r in score(model,data,manifest,mode,device):
                    allrows.append(dict(split=split,mode=mode,seed=seed,**r))
    with (out/"decisions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
    (out/"manifest.json").write_text(json.dumps(dict(data_manifest_sha=sha(root/"manifest.json"),torch=torch.__version__,
         device=str(device),device_name=torch.cuda.get_device_name(0) if args.device=="cuda" else "CPU",
         seeds=[11,22,33],epochs=30,model="macro-action terminal predictor",note="OOD oracle has split-specific prior; gap includes prior mismatch"),indent=2))
if __name__=="__main__": main()
