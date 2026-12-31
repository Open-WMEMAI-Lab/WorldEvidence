"""Secondary descriptive analyses from archived per-context CSV and evaluator labels."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from pla02 import ci
def analyze(root):
    cfg=json.loads(Path(__file__).with_name("protocol.json").read_text())
    ds=cfg["domains"];n=cfg["contexts_per_domain"]["test"];nv=cfg["primary_noise"]
    rows=list(csv.DictReader((root/"test_context_metrics.csv").open()))
    per={}
    for r in rows:
        if float(r["noise"])!=nv:continue
        key=tuple(r[k] for k in ("domain","stage","branch","design","method"))
        if key not in per:per[key]=np.full((n,2),np.nan)
        per[key][int(r["context"])]=[r["mode0_mse"],r["mode1_mse"]]
    assert all(np.isfinite(x).all() for x in per.values())
    rng=np.random.default_rng(cfg["seeds"]["bootstrap"]+123)
    # Secondary interval analyses, no multiplicity correction.
    sec=[]
    for branch in ("return","alternate"):
        for design in ("sparse","balanced","both"):
            dd=["sparse","balanced"] if design=="both" else [design]
            for l,r in [("reset","component_memory"),("placebo_component","component_memory")]:
                diff=np.stack([np.mean([(per[d,"stage2",branch,a,l]-per[d,"stage2",branch,a,r]).mean(axis=1) for a in dd],axis=0) for d in ds])
                sec.append(dict(stage="stage2",branch=branch,design=design,contrast=f"{l} minus {r}",**ci(diff,rng,cfg["bootstrap_draws"])))
    for l,r in [("reset","recent"),("reset","component_memory"),("joint_memory","component_memory")]:
        changed=[];preserved=[]
        for d in ds:
            labels=np.load(root/f"test_{d}_EVALUATOR_ONLY.npz")
            k=labels["changed_mode"];diff=per[d,"stage1","partial_change","balanced",l]-per[d,"stage1","partial_change","balanced",r]
            changed.append(diff[np.arange(n),k]);preserved.append(diff[np.arange(n),1-k])
        for name,data in [("changed",changed),("preserved",preserved),("preserved_minus_changed",np.array(preserved)-np.array(changed))]:
            sec.append(dict(stage="stage1",group=name,contrast=f"{l} minus {r}",**ci(np.stack(data),rng,cfg["bootstrap_draws"])))
    (root/"test_secondary_analysis.json").write_text(json.dumps(sec,indent=2)+"\n")
    for a in sec:
        if a["contrast"] in ("reset minus component_memory","reset minus recent") and (a.get("design")=="both" or a["stage"]=="stage1"):print(a)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));analyze(p.parse_args().results)
