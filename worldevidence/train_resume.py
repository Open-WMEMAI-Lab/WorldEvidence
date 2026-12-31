"""Epoch-resumable execution of the unchanged V3 predictive controls."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import zipfile
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .learn import Predictor, examples, loss, load, score

SCIENCE="9c3a8c66f71be5c8739c5d66585295e4cca7d6e9"
MODES=("blind","history")
SEEDS=(11,22,33)
EPOCHS=30

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,obj):
    t=p.with_suffix(".tmp"); t.write_text(json.dumps(obj,indent=2,allow_nan=False)); t.replace(p)
def save(p,obj):
    t=p.with_suffix(".tmp"); torch.save(obj,t); t.replace(p)
def snapshot(out,archive):
    archive.parent.mkdir(parents=True,exist_ok=True)
    t=archive.with_suffix(".tmp")
    with zipfile.ZipFile(t,"w",compression=zipfile.ZIP_STORED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.suffix!=".tmp": z.write(p,p.name)
    os.replace(t,archive)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True); ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--limit",type=int,default=30)
    args=ap.parse_args(); root=args.data; out=args.out
    if args.limit<0: ap.error("Invalid epoch limit")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required; enable Kaggle GPU")
    def git(*a): return subprocess.check_output(["git",*a],text=True).strip()
    if git("status","--porcelain","--untracked-files=no") or git("diff",SCIENCE,"HEAD","--","worldevidence/learn.py"):
        raise RuntimeError("Frozen learning implementation changed")
    m=json.loads((root/"manifest.json").read_text())
    digest=sha(root/"manifest.json")
    if digest!=json.loads((root/"complete.json").read_text())["manifest_sha"]: raise RuntimeError("Manifest mismatch")
    if json.loads((root/"audit.json").read_text())["status"]!="recorded_data_audit_passed": raise RuntimeError("Dataset audit required")
    out.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    device=torch.device("cuda")
    contract=dict(data_manifest_sha=digest,scientific_commit=SCIENCE,torch=torch.__version__,
        numpy=np.__version__,device="cuda",device_name=torch.cuda.get_device_name(0),
        seeds=list(SEEDS),epochs=EPOCHS,model="macro-action terminal predictor",
        note="OOD oracle has split-specific prior; gap includes prior mismatch")
    cp=out/"training_contract.json"
    if cp.exists() and json.loads(cp.read_text())!=contract: raise RuntimeError("Different data/software/GPU contract")
    if not cp.exists(): write(cp,contract)
    train=load(root,m,"train"); val=load(root,m,"validation")
    budget=args.limit
    for mode in MODES:
        for seed in SEEDS:
            statefile=out/f"{mode}-{seed}-state.pt"; bestfile=out/f"{mode}-{seed}.pt"
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model=Predictor(m["plans"]).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
            gen=torch.Generator().manual_seed(seed)
            tr=DataLoader(examples(train,m["budgets"],mode),batch_size=128,shuffle=True,generator=gen)
            va=DataLoader(examples(val,m["budgets"],mode),batch_size=128)
            logs=[]; best=float("inf"); best_state=None
            if statefile.exists():
                s=torch.load(statefile,map_location="cpu",weights_only=True)
                model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"])
                gen.set_state(s["generator"]); torch.set_rng_state(s["rng"])
                torch.cuda.set_rng_state(s["cuda_rng"],device)
                logs=s["logs"]; best=s["best"]; best_state=s["best_model"]
                save(bestfile,best_state); write(out/f"{mode}-{seed}.json",logs)
            for epoch in range(len(logs),EPOCHS):
                if budget==0:
                    snapshot(out,args.archive)
                    print("Epoch budget reached; rerun the same command to resume.",flush=True); return
                model.train(); total=0.; n=0
                for batch in tr:
                    opt.zero_grad(); l=loss(model,batch,device)
                    if not torch.isfinite(l): raise RuntimeError("Nonfinite training loss")
                    l.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                    total+=l.item()*len(batch[0]); n+=len(batch[0])
                model.eval()
                with torch.no_grad(): v=sum(loss(model,b,device).item()*len(b[0]) for b in va)/len(va.dataset)
                if not np.isfinite(v): raise RuntimeError("Nonfinite validation loss")
                logs.append(dict(epoch=epoch,train=total/n,validation=v))
                if v<best:
                    best=v; best_state={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
                # Atomic state is authoritative; reconstruct derived best/log files on resume.
                save(statefile,dict(model=model.state_dict(),optimizer=opt.state_dict(),generator=gen.get_state(),
                    rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),logs=logs,best=best,best_model=best_state))
                save(bestfile,best_state); write(out/f"{mode}-{seed}.json",logs)
                snapshot(out,args.archive); budget-=1
                print(mode,seed,epoch+1,"/30",round(total/n,5),round(v,5),"checkpoint saved",flush=True)
    # Complete all six training runs before opening the test data.
    for split in ("id","mass","friction","joint"):
        p=out/f"{split}.csv"
        if p.exists(): continue
        data=load(root,m,split); rows=[]
        for mode in MODES:
            for seed in SEEDS:
                model=Predictor(m["plans"]).to(device)
                model.load_state_dict(torch.load(out/f"{mode}-{seed}.pt",map_location=device,weights_only=True)); model.eval()
                rows.extend(dict(split=split,mode=mode,seed=seed,**r) for r in score(model,data,m,mode,device))
                print("Evaluated",split,mode,seed,flush=True)
        t=p.with_suffix(".tmp")
        with t.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        t.replace(p); snapshot(out,args.archive)
    t=out/"decisions.tmp"
    with t.open("w") as f:
        for i,split in enumerate(("id","mass","friction","joint")):
            with (out/f"{split}.csv").open() as r:
                if i: next(r)
                for line in r: f.write(line)
    t.replace(out/"decisions.csv")
    write(out/"manifest.json",contract)
    write(out/"complete.json",dict(data_manifest_sha=digest,training_runs=6,epochs_per_run=EPOCHS,decisions_sha=sha(out/"decisions.csv")))
    snapshot(out,args.archive); print("All training and evaluations complete",flush=True)
if __name__=="__main__": main()
