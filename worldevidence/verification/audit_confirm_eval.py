"""Validate V4 evaluation record coverage and primary summary against CSVs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .empirical import ci
from .restore_v3 import WEIGHTS, sha

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    m=json.loads((a.data/"manifest.json").read_text())
    done=json.loads((a.out/"complete.json").read_text())
    summary=json.loads((a.out/"summary.json").read_text())
    if done["data_manifest_sha"]!=sha(a.data/"manifest.json") or done["weights"]!=WEIGHTS:
        raise RuntimeError("Wrong evaluation provenance")
    if set(summary)!=set(m["design"]) or len(m["design"])!=6:
        raise RuntimeError("Incomplete cohort coverage")
    neural_total=empirical_total=0; records={}
    for split,(_,count,_) in m["design"].items():
        primary={}; seen=set()
        with (a.out/f"{split}-neural.csv").open() as f:
            for r in csv.DictReader(f):
                mode,seed=r["mode"],int(r["seed"])
                c,p,k,g=(int(r[x]) for x in ("context","probe","budget","goal"))
                key=(mode,seed,c,p,k,g)
                if r["split"]!=split or mode not in ("blind","history") or seed not in (11,22,33) or not 0<=c<count or p not in m["probes"] or k not in m["budgets"] or not 0<=g<len(m["offsets"]) or key in seen:
                    raise RuntimeError(f"Invalid/duplicate neural record: {key}")
                seen.add(key)
                u,s=(float(r[x]) for x in ("utility","success"))
                if not (0<=u<=1 and 0<=s<=1): raise RuntimeError("Invalid outcome")
                if p!=0 and k==40:
                    primary.setdefault((mode,c),[]).append((u,s))
        expected=count*6*len(m["probes"])*len(m["budgets"])*len(m["offsets"])
        if len(seen)!=expected: raise RuntimeError("Missing neural records")
        neural_total+=len(seen)
        def avg(mode,c):
            v=primary[mode,c]
            if len(v)!=3*2*len(m["offsets"]): raise RuntimeError("Missing primary observations")
            return np.mean(v,axis=0)
        blind=np.stack([avg("blind",c) for c in range(count)])
        history=np.stack([avg("history",c) for c in range(count)])
        for name,v in (("gru_blind",blind),("gru_history",history),("gru_history_minus_gru_blind",history-blind)):
            for i,metric in enumerate(("utility","success")):
                actual=ci(v[:,i])
                for key,val in actual.items():
                    np.testing.assert_allclose(val,summary[split][name][metric][key],atol=1e-10,rtol=0)
        seen=set()
        with (a.out/f"{split}-empirical.csv").open() as f:
            for r in csv.DictReader(f):
                mode,rule=r["mode"],r["rule"]
                c,p,k=(int(r[x]) for x in ("context","probe","budget"))
                key=(mode,rule,c,p,k)
                if r["split"]!=split or mode not in ("blind","history") or rule not in ("expectation","mean_endpoint") or not 0<=c<count or p not in m["probes"] or k not in m["budgets"] or key in seen:
                    raise RuntimeError(f"Invalid empirical record: {key}")
                seen.add(key)
                if not all(0<=float(r[x])<=1 for x in ("utility","success")): raise RuntimeError("Invalid outcome")
        if len(seen)!=count*4*len(m["probes"])*len(m["budgets"]): raise RuntimeError("Missing empirical records")
        empirical_total+=len(seen)
        records[split]={"contexts":count,"neural_rows":expected,"empirical_rows":len(seen)}
    receipt={"status":"record_coverage_and_primary_summary_verified","neural_rows":neural_total,
        "empirical_rows":empirical_total,"cohorts":records,"data_manifest_sha":done["data_manifest_sha"]}
    (a.out/"evaluation_audit.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2),flush=True)
if __name__=="__main__": main()
