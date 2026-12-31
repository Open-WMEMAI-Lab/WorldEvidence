"""Measure value of logged observations versus controller-action side information."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from .oracle import evaluate
from .empirical import ci

FACTORS=(1,4,16)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(root,out):
    m=json.loads((root/"manifest.json").read_text())
    if sha(root/"manifest.json")!=json.loads((root/"complete.json").read_text())["manifest_sha"]:
        raise RuntimeError("Invalid manifest")
    if json.loads((root/"audit.json").read_text())["status"]!="recorded_data_audit_passed":
        raise RuntimeError("Recorded-data audit required")
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; summary={}
    for split,(start,count,_) in m["design"].items():
        if split in ("train","validation"): continue
        deltas=[]
        for seed in range(start,start+count):
            p=root/split/f"{seed}.npz"
            if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]: raise RuntimeError("Bad shard")
            with np.load(p,allow_pickle=False) as d:
                primary=[]
                for i,probe in enumerate(m["probes"]):
                    q,a=d["q"][:,probe],d["a"][:,probe]
                    for j,k in enumerate(m["budgets"]):
                        for l,metric in enumerate(("utility","success")):
                            u=d[metric]; previous=None
                            for f in FACTORS:
                                b=[]
                                for actions in (False,True):
                                    v=evaluate(q//f,a if actions else np.zeros_like(a),u,k)
                                    b.append(v["bayes"])
                                    if f==1 and actions:
                                        np.testing.assert_allclose(v["bayes"],d["oracle"][i,j,l,1],atol=1e-12)
                                    rows.append(dict(split=split,context=seed,probe=probe,budget=k,
                                        metric=metric,bin_mm=2*f,actions=int(actions),classes=v["classes"],
                                        bayes=float(v["bayes"].mean()),gap=float(v["evidence_deficit"].mean())))
                                if np.any(b[1]+1e-12<b[0]): raise RuntimeError("Information inequality failed")
                                if previous is not None and np.any(np.asarray(previous)+1e-12<np.asarray(b)):
                                    raise RuntimeError("Nested quantization inequality failed")
                                previous=b
                                if probe!=0 and k==28 and f==16 and metric=="utility":
                                    primary.append(float((b[1]-b[0]).mean()))
                deltas.append(np.mean(primary))
        summary[split]=ci(deltas)
        print(split,"logged-action value at 32 mm / step 28",summary[split],flush=True)
    with (out/"channels.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/"complete.json").write_text(json.dumps(dict(data_manifest_sha=sha(root/"manifest.json"),
        records=len(rows),note="Observation-log coarsening, not a new closed-loop sensor controller."),indent=2))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();audit(a.data,a.out)
if __name__=="__main__": main()
