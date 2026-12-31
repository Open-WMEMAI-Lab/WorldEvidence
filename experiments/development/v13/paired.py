"""V13 paired inference on audited simulator outcomes, conditional on fitted controllers."""
import argparse
import math
from pathlib import Path
import numpy as np
from .sequential_v13 import TASKS, MODES, DESIGN, GOALS, sha, read, write, require

def paired(a,b):
    a=np.asarray(a,dtype=np.int64);b=np.asarray(b,dtype=np.int64)
    require(a.shape==b.shape and a.ndim==1 and len(a)>0,"Unpaired episodes")
    d=a-b;n=len(d);win=int((d==1).sum());loss=int((d==-1).sum());k=win+loss
    # Exact conditional McNemar under exchangeable discordant pairs.
    p=min(1.,2*sum(math.comb(k,i) for i in range(min(win,loss)+1))/2**k)
    rng=np.random.default_rng(20261129)
    boot=d[rng.integers(0,n,size=(20000,n))].mean(1)
    return dict(n=n,wins=win,losses=loss,ties=n-k,delta=float(d.mean()),
                percentile_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                exact_mcnemar_p=p,paired_deltas=d.tolist())

def run(root,out):
    a=read(root/"audit.json")
    require(a["status"]=="sequential_simulator_trace_audit","Trace audit required")
    expected={(task,split,seed,mode) for ti,task in enumerate(TASKS)
              for split in ("id","joint","joint_delay")
              for seed in range(DESIGN[split][0]+ti*10000,DESIGN[split][0]+ti*10000+DESIGN[split][1])
              for mode in MODES}
    lookup={(r["task"],r["split"],r["seed"],r["mode"]):r for r in a["records"]}
    require(set(lookup)==expected and len(a["records"])==len(expected),"Incomplete paired design")
    for (t,s,seed,m),r in lookup.items():
        require(sha(root/t/s/f"{seed}-{m}.npz")==r["sha256"],"Trace changed")
        require(type(r["success"]) is bool and r["success"]==(r["completed"]==GOALS),"Outcome inconsistent")
    report={}
    for t in TASKS:
        report[t]={}
        for s in ("id","joint","joint_delay"):
            seeds=sorted({k[2] for k in expected if k[:2]==(t,s)})
            report[t][s]={}
            for m in ("guarded","lookahead"):
                aa=[lookup[t,s,j,m] for j in seeds];bb=[lookup[t,s,j,"greedy"] for j in seeds]
                q=paired([x["success"] for x in aa],[x["success"] for x in bb])
                q["mean_goals_delta"]=float(np.mean([x["completed"]-y["completed"] for x,y in zip(aa,bb)]))
                q["seeds"]=seeds;report[t][s][m]=q
    ds=[np.array(report[t]["joint_delay"]["guarded"]["paired_deltas"]) for t in TASKS]
    rng=np.random.default_rng(20261129)
    boot=np.mean([d[rng.integers(0,len(d),size=(20000,len(d)))].mean(1) for d in ds],axis=0)
    primary=dict(task_macro_delta=float(np.mean([d.mean() for d in ds])),
                 stratified_percentile_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    write(out,dict(status="paired_simulator_outcomes",source_sha=sha(root/"audit.json"),
                  primary=primary,by_task=report,
                  limits="Conditional on fixed fitted ensemble and simulator task design. Bootstrap approximate; degenerate samples may yield zero-width intervals. McNemar p-values exploratory and unadjusted; no inference about physical deployment or unseen tasks."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.root,a.out)
