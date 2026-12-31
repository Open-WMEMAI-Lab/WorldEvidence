"""Evaluate six frozen V3 checkpoints on new V4 cohorts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .learn import Predictor,load,score
from . import empirical as emp

from .restore_v3 import WEIGHTS, recover_weight_bundle, recover_for_evaluation, verify

MODES=("blind","history")
SEEDS=(11,22,33)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def checked(root):
    m=json.loads((root/"manifest.json").read_text())
    if sha(root/"manifest.json")!=json.loads((root/"complete.json").read_text())["manifest_sha"]:
        raise RuntimeError("Manifest mismatch")
    if json.loads((root/"audit.json").read_text())["status"]!="recorded_data_audit_passed":
        raise RuntimeError("Audit required")
    return m
def write_rows(p,rows):
    t=p.with_suffix(".tmp")
    with t.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(p)
def main():
    ap=argparse.ArgumentParser()
    for k in ("reference","data","out"): ap.add_argument("--"+k,type=Path,required=True)
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--learned",type=Path)
    source.add_argument("--weights-archive",type=Path)
    source.add_argument("--recover-from",type=Path,help="Kaggle input root; recover actual frozen checkpoint bytes")
    ap.add_argument("--scratch",type=Path,default=Path("/tmp/worldevidence"))
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    if a.recover_from is not None:
        a.learned=recover_for_evaluation(a.recover_from,a.scratch)
    if a.weights_archive is not None:
        a.learned=recover_weight_bundle(a.weights_archive,out.parent/"verified-weights-v3")
    if a.learned is None or not verify(a.learned,"learned"):
        raise RuntimeError("Six exact V3 checkpoints required. Supply --weights-archive with the verified recovery ZIP, or --learned with a verified directory. Do not retrain.")
    print("Verified six frozen checkpoints:",a.learned,flush=True)
    old,m=checked(a.reference),checked(a.data)
    if sha(a.reference/"manifest.json")!=emp.DATA_SHA or m["protocol"]!="push-confirm-v4":
        raise RuntimeError("Wrong reference or confirmatory data")
    for k in ("plans","probes","offsets","horizon","budgets","packages"):
        if m[k]!=old[k]: raise RuntimeError("Protocol mismatch: "+k)
    torch.set_num_threads(4)
    device=torch.device(a.device)
    if a.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    models={}
    for mode in MODES:
        for seed in SEEDS:
            net=Predictor(m["plans"]).to(device)
            net.load_state_dict(torch.load(a.learned/f"{mode}-{seed}.pt",map_location=device,weights_only=True),strict=True)
            net.eval();models[mode,seed]=net
    # Hyperparameter selection exclusively on original train and validation.
    train,val=emp.read(a.reference,old,"train"),emp.read(a.reference,old,"validation")
    settings={mode:emp.fit(train,val,old,mode=="history") for mode in MODES}
    (out/"settings.json").write_text(json.dumps(settings,indent=2))
    summary={}
    (out/"complete.json").unlink(missing_ok=True)
    for split,(start,count,_) in m["design"].items():
        print("Evaluating fresh cohort:",split,flush=True)
        d=load(a.data,m,split); e=emp.read(a.data,m,split)
        rows=[]; empirical=[]; primary={}
        for (mode,seed),net in models.items():
            r=score(net,d,m,mode,device)
            print("Evaluated",split,mode,seed,flush=True)
            rows.extend(dict(split=split,mode=mode,seed=seed,**v) for v in r)
            values=[v for v in r if v["budget"]==40 and v["probe"]!=0]
            x=np.zeros((count,2));n=np.zeros(count)
            for v in values:
                c=v["context"];x[c]+=[v["utility"],v["success"]];n[c]+=1
            if not np.all(n==2*len(m["offsets"])): raise RuntimeError("Missing primary rows")
            primary.setdefault("gru_"+mode,[]).append(x/n[:,None])
        write_rows(out/f"{split}-neural.csv",rows)
        for mode,(n,_) in settings.items():
            for i,probe in enumerate(m["probes"]):
                for k in m["budgets"]:
                    dist=emp.distribution(train,e,i,k,mode=="history",n)
                    for rule in ("expectation","mean_endpoint"):
                        u,s=emp.evaluate(e,emp.choose(dist,np.asarray(m["offsets"]),rule))
                        empirical.extend(dict(split=split,mode=mode,rule=rule,probe=probe,budget=k,
                            context=c,utility=float(x),success=float(y)) for c,(x,y) in enumerate(zip(u,s)))
                        if probe!=0 and k==40:
                            primary.setdefault("emp_"+mode+"_"+rule,[]).append(np.stack([u,s],axis=-1))
        write_rows(out/f"{split}-empirical.csv",empirical)
        # Uniform random macro-action expected score, evaluated analytically.
        random=np.stack([d[4].mean((1,2,3)),d[5].mean((1,2,3))],axis=-1)
        primary={k:np.mean(v,axis=0) for k,v in primary.items()}
        primary["uniform_random_expected"]=random
        result={k:dict(utility=emp.ci(v[:,0]),success=emp.ci(v[:,1])) for k,v in primary.items()}
        for a1,b1 in (("gru_history","gru_blind"),("emp_history_expectation","emp_blind_expectation"),
                      ("gru_history","emp_history_expectation"),("emp_history_expectation","emp_history_mean_endpoint")):
            delta=primary[a1]-primary[b1]
            result[a1+"_minus_"+b1]=dict(utility=emp.ci(delta[:,0]),success=emp.ci(delta[:,1]))
        j=m["budgets"].index(40); active=[i for i,p in enumerate(m["probes"]) if p!=0]
        oracle=d[6][:,active,j,0].mean((1,3))
        result["utility_oracle"]={k:emp.ci(oracle[:,i]) for i,k in enumerate(("privileged","bayes","gap"))}
        summary[split]=result
        t=out/"summary.tmp"
        t.write_text(json.dumps(summary,indent=2,allow_nan=False));t.replace(out/"summary.json")
        print(split,json.dumps(result),flush=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/"complete.json").write_text(json.dumps(dict(status="frozen_checkpoint_v4_evaluation",
        data_manifest_sha=sha(a.data/"manifest.json"),reference_manifest_sha=emp.DATA_SHA,
        weights=WEIGHTS,torch=str(torch.__version__),numpy=np.__version__,device=str(device),
        cohorts=list(m["design"])),indent=2))
if __name__=="__main__": main()
