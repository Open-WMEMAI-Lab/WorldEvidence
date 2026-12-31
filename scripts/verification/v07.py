"""Compare a fresh V7 execution to the exact original archived records."""
import argparse
import hashlib
import json
import math
import shutil
import tempfile
import zipfile
from pathlib import Path
import numpy as np

ARCHIVE_SHA = "e14ed3bf069460a0acef52c8a8cfc9d7732e9bc0020e0bea20f8a5040f0f9fe7"
KEY = ("context","seed","task","split","episode","condition","horizon","mode")
FIELDS = ("latent_nmse","position_error_m")
RUNS = [f"context{c}-seed{s}" for c in (1,3) for s in (11,22,33)]

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def read(p):
    return json.loads(p.read_text())

def scalar_stats(old, new):
    if len(old) != len(new) or len(old)==0:
        raise ValueError("Mismatched numeric vectors")
    differences = []
    worst = None
    relative = []
    for i,(a,b) in enumerate(zip(old,new)):
        a,b=float(a),float(b)
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Nonfinite metric")
        delta=abs(b-a)
        differences.append(delta)
        if a: relative.append(delta/abs(a))
        if worst is None or delta>worst[0]:
            worst=(delta,i,a,b)
    return {"values":len(old),"exact":sum(d==0 for d in differences),
            "nonidentical":sum(d!=0 for d in differences),
            "max_absolute_difference":worst[0],"mean_absolute_difference":math.fsum(differences)/len(differences),
            "max_relative_difference_nonzero_reference":max(relative,default=0.)},worst

def record_map(records, expected):
    if len(records)!=expected:
        raise ValueError(f"Expected {expected} records, received {len(records)}")
    m={}
    for r in records:
        if set(r)!=set(KEY+FIELDS):
            raise ValueError("Unexpected record columns")
        k=tuple(r[x] for x in KEY)
        if k in m: raise ValueError("Duplicate forecast key")
        m[k]=r
    return m

def compare_records(old,new,expected=122880):
    old,new=record_map(old,expected),record_map(new,expected)
    if old.keys()!=new.keys(): raise ValueError("Different forecast key sets")
    keys=sorted(old)
    report={}
    for f in FIELDS:
        stats,worst=scalar_stats([old[k][f] for k in keys],[new[k][f] for k in keys])
        stats["largest_difference_record"]={"key":dict(zip(KEY,keys[worst[1]])),"original":worst[2],"fresh":worst[3]}
        report[f]=stats
    return {"matched_rows":expected,"numeric_values":expected*len(FIELDS),"fields":report}

def numeric_leaves(o, path=()):
    if isinstance(o,dict):
        for key in sorted(o):
            yield from numeric_leaves(o[key],path+(str(key),))
    elif isinstance(o,list):
        for i,v in enumerate(o):
            yield from numeric_leaves(v,path+(str(i),))
    elif isinstance(o,(int,float)) and not isinstance(o,bool):
        yield path,o
    else:
        raise ValueError(f"Unexpected nonnumeric value at {path}: {o!r}")

def compare_numeric(old,new,expected,include_deltas=False):
    a,b=dict(numeric_leaves(old)),dict(numeric_leaves(new))
    if a.keys()!=b.keys() or len(a)!=expected:
        raise ValueError(f"Metric key/count mismatch: {len(a)}, {len(b)}, expected {expected}")
    keys=sorted(a)
    stats,worst=scalar_stats([a[k] for k in keys],[b[k] for k in keys])
    stats["largest_difference_metric"]={"path":"/".join(keys[worst[1]]),"original":worst[2],"fresh":worst[3]}
    if include_deltas:
        stats["all_deltas"]=[{"path":"/".join(k),"original":a[k],"fresh":b[k],"difference":float(b[k])-float(a[k])} for k in keys]
    return stats

def compare_probe(old,new):
    report={}
    with np.load(old,allow_pickle=False) as a,np.load(new,allow_pickle=False) as b:
        if set(a.files)!=set(b.files) or set(a.files)!={"mean","scale","beta","std"}:
            raise ValueError("Different probe arrays")
        for k in a.files:
            x,y=a[k],b[k]
            if x.shape!=y.shape or x.dtype!=y.dtype:
                raise ValueError("Different probe shape/dtype")
            stats,_=scalar_stats(x.ravel(),y.ravel())
            report[k]={"shape":list(x.shape),"dtype":str(x.dtype),**stats}
    return report

def compare(reference,fresh,out,check_weights=True):
    ref,fr=reference,fresh
    rcontract,c=read(ref/"contract.json"),read(fr/"contract.json")
    if rcontract!=c: raise ValueError("Original training contract differs from fresh runtime/data/source contract")
    contract_sha=sha(fr/"contract.json")
    record_sha=sha(fr/"evaluation/records.json")
    run_complete=read(fr/"complete.json")
    if run_complete!={"status":"six_frozen_visual_models","contract_sha":contract_sha,"runs":6,"epochs_per_run":8}:
        raise ValueError("Training incomplete")
    mark=read(fr/"evaluation/complete.json")
    if mark["records"]!=122880 or mark["contract_sha"]!=contract_sha or mark["records_sha"]!=record_sha:
        raise ValueError("Evaluation complete marker mismatch")
    old_records=read(ref/"evaluation/records.json")
    new_records=read(fr/"evaluation/records.json") if ref!=fr else old_records
    records=compare_records(old_records,new_records)
    del old_records,new_records
    groups={}
    for name,n in (("summary.json",7680),("paired.json",3840),("context3_minus_context1_position_m.json",480)):
        groups[name]=compare_numeric(read(ref/"evaluation"/name),read(fr/"evaluation"/name),n,True)
    runs={}
    for run in RUNS:
        oldm,newm=read(ref/run/"complete.json"),read(fr/run/"complete.json")
        if newm["epochs"]!=8 or newm["contract_sha"]!=contract_sha:
            raise ValueError(f"Incomplete fit: {run}")
        if check_weights and sha(fr/run/"best.pt")!=newm["weights_sha"]:
            raise ValueError(f"Invalid fresh checkpoint: {run}")
        x,y=read(ref/run/"learning.json"),read(fr/run/"learning.json")
        if [a["epoch"] for a in x]!=list(range(1,9)) or [a["epoch"] for a in y]!=list(range(1,9)):
            raise ValueError(f"Incomplete training curves: {run}")
        rr=read(fr/"evaluation"/f"{run}.receipt.json")
        if rr["weights_sha"]!=newm["weights_sha"] or rr["contract_sha"]!=contract_sha or rr["result_sha"]!=sha(fr/"evaluation"/f"{run}.json"):
            raise ValueError(f"Invalid evaluation receipt: {run}")
        od,nd=read(ref/"evaluation"/f"{run}.json")["diagnostics"],read(fr/"evaluation"/f"{run}.json")["diagnostics"]
        runs[run]={"epochs":8,"original_weights_sha":oldm["weights_sha"],"fresh_weights_sha":newm["weights_sha"],
                   "weights_byte_identical":oldm["weights_sha"]==newm["weights_sha"],
                   "training_curves":compare_numeric(x,y,56),
                   "diagnostics":compare_numeric(od,nd,5),
                   "original_diagnostics":od,"fresh_diagnostics":nd,
                   "probe_arrays":compare_probe(ref/"evaluation"/f"{run}-probe.npz",fr/"evaluation"/f"{run}-probe.npz")}
    out.mkdir(parents=True,exist_ok=True)
    summary={"scope":"Fresh held-out forecasting using the six exact original V7 frozen checkpoints. Archived training curves are copied for identity verification, not retrained. Numerical drift is measured, not suppressed.",
             "training_contract_sha256":contract_sha,"original_training_runs":6,"original_epochs_each":8,"fresh_training_runs":0,
             "matched_forecast_rows":records["matched_rows"],"record_comparison":records,
             "group_comparison":{k:{a:b for a,b in v.items() if a!="all_deltas"} for k,v in groups.items()},
             "runs":runs}
    (out/"comparison.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/"group_deltas.json").write_text(json.dumps({k:v["all_deltas"] for k,v in groups.items()},indent=2,allow_nan=False))
    print(json.dumps({"original_training_runs":6,"original_epochs_each":8,"fresh_training_runs":0,
                      "matched_forecast_rows":records["matched_rows"],
                      "forecast_fields":records["fields"],
                      "group_numeric_counts":summary["group_comparison"]},indent=2),flush=True)
    return summary

def stage(archive, reference, fresh):
    """Extract the reference results and initialize a new frozen-model run."""
    archive, reference, fresh = map(Path, (archive, reference, fresh))
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("V7 archive checksum mismatch")
    if reference.exists() or fresh.exists() or reference.resolve() == fresh.resolve():
        raise FileExistsError("Choose separate, new reference and evaluation directories")
    reference.parent.mkdir(parents=True, exist_ok=True)
    fresh.parent.mkdir(parents=True, exist_ok=True)
    tmp_ref = Path(tempfile.mkdtemp(dir=reference.parent, prefix=".v07-reference-"))
    tmp_fresh = Path(tempfile.mkdtemp(dir=fresh.parent, prefix=".v07-frozen-"))
    try:
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
                raise ValueError("Invalid V7 archive")
            names = ["complete.json", "contract.json"]
            for run in RUNS:
                names.extend([f"{run}/{name}" for name in ("best.pt", "complete.json", "learning.json")])
            results = ["complete.json", "records.json", "summary.json", "paired.json",
                       "context3_minus_context1_position_m.json"]
            for run in RUNS:
                results.extend([run + suffix for suffix in (".json", ".receipt.json", "-probe.npz")])
            for name in names + ["evaluation/" + n for n in results]:
                path = tmp_ref / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            for name in names:
                target = tmp_fresh / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(tmp_ref / name, target)
        contract_sha = sha(tmp_ref / "contract.json")
        for run in RUNS:
            meta = read(tmp_ref / run / "complete.json")
            if meta["epochs"] != 8 or meta["contract_sha"] != contract_sha:
                raise ValueError(f"Training metadata mismatch: {run}")
            if sha(tmp_ref / run / "best.pt") != meta["weights_sha"]:
                raise ValueError(f"Checkpoint checksum mismatch: {run}")
            if sha(tmp_fresh / run / "best.pt") != meta["weights_sha"]:
                raise ValueError(f"Staged checkpoint mismatch: {run}")
        ev = read(tmp_ref / "evaluation/complete.json")
        if ev["records"] != 122880 or sha(tmp_ref / "evaluation/records.json") != ev["records_sha"]:
            raise ValueError("Original forecast records mismatch")
        tmp_ref.rename(reference)
        tmp_fresh.rename(fresh)
        print("Six original checkpoints and reference evaluation verified.")
    finally:
        shutil.rmtree(tmp_ref, ignore_errors=True)
        shutil.rmtree(tmp_fresh, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="stage", required=True)
    setup = sub.add_parser("stage", help="Verify the original archive and stage the checkpoints")
    setup.add_argument("--archive", type=Path, required=True)
    setup.add_argument("--reference", type=Path, required=True)
    setup.add_argument("--fresh", type=Path, required=True)
    verify = sub.add_parser("compare", help="Compare regenerated forecasts against the original")
    verify.add_argument("--reference", type=Path, required=True)
    verify.add_argument("--fresh", type=Path, required=True)
    verify.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.stage == "stage":
        stage(args.archive, args.reference, args.fresh)
    else:
        if args.reference.resolve() == args.fresh.resolve():
            ap.error("Provide separate reference and regenerated output directories")
        compare(args.reference, args.fresh, args.out)
