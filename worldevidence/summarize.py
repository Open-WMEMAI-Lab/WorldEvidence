"""Context-level paired uncertainty for the frozen physical benchmark."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def ci(x):
    x=np.asarray(x,dtype=float)
    rng=np.random.default_rng(20261125)
    b=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)),contexts=len(x))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True); ap.add_argument("--learned",type=Path)
    args=ap.parse_args(); root=args.data
    m=json.loads((root/"manifest.json").read_text())
    if sha(root/"manifest.json")!=json.loads((root/"complete.json").read_text())["manifest_sha"]: raise RuntimeError("Manifest mismatch")
    report={"protocol":m["protocol"],"primary":{},"curves":[],"learned":[]}
    for split in ("id","mass","friction","joint"):
        start,count,_=m["design"][split]; rows=[]; cls=[]
        for seed in range(start,start+count):
            p=root/split/f"{seed}.npz"
            if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]: raise RuntimeError("Checksum mismatch")
            with np.load(p,allow_pickle=False) as d: rows.append(d["oracle"]); cls.append(d["classes"])
        x=np.stack(rows); c=np.stack(cls)
        j40=m["budgets"].index(40)
        report["primary"][split]={}
        for metric,l in (("utility",0),("success",1)):
            gap=x[:,0,0,l,2].mean(-1)
            gain=(x[:,1:,j40,l,1].mean(1)-x[:,0,j40,l,1]).mean(-1)
            report["primary"][split][metric]={"initial_gap":ci(gap),"probe_gain_40":ci(gain),
                "contexts_positive_gap":int((gap>1e-6).sum())}
            for i,p in enumerate(m["probes"]):
                for j,k in enumerate(m["budgets"]):
                    report["curves"].append(dict(split=split,metric=metric,probe=p,budget=k,
                        bayes=ci(x[:,i,j,l,1].mean(-1)),gap=ci(x[:,i,j,l,2].mean(-1)),
                        mean_classes=float(c[:,i,j].mean())))
    if args.learned:
        meta=json.loads((args.learned/"manifest.json").read_text())
        if meta["data_manifest_sha"]!=sha(root/"manifest.json"): raise RuntimeError("Learned data mismatch")
        groups=defaultdict(list)
        with (args.learned/"decisions.csv").open() as f:
            for r in csv.DictReader(f):
                key=tuple(r[k] for k in ("split","mode","seed","probe","budget","context"))
                groups[key].append(float(r["utility"]))
        # Average goals within a context, then fixed three trained seeds;
        # bootstrap contexts. Report individual seed means separately.
        pairs=defaultdict(dict)
        for key,v in groups.items():
            if len(v)!=len(m["offsets"]): raise RuntimeError("Missing or duplicate goals")
            split,mode,seed,p,k,c=key
            pairs[(split,p,k,c)][mode,seed]=np.mean(v)
        results=defaultdict(list)
        for (split,p,k,c),v in pairs.items():
            deltas=[v["history",seed]-v["blind",seed] for seed in ("11","22","33")]
            results[split,p,k].append(deltas)
        for (split,p,k),v in sorted(results.items()):
            a=np.asarray(v)
            if len(a)!=m["design"][split][1]: raise RuntimeError("Missing context")
            report["learned"].append(dict(split=split,probe=int(p),budget=int(k),
                history_minus_blind=ci(a.mean(1)),seed_means=a.mean(0).tolist()))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report["primary"],indent=2))
if __name__=="__main__": main()
