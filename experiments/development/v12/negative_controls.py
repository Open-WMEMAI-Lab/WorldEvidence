"""Evaluate negative input controls for V12 factual forecasts on recorded data."""
import argparse
import itertools
from pathlib import Path
import numpy as np
from .real_v12 import load, split, read, check, contract, weights, metrics, SEEDS, LAM, SCALE
from .real_v10 import features, solve
from .real_v9 import digest, write, save

def derange(ep, step, ids, seed):
    """Within-episode rotation: preserves the exact multiset of action windows."""
    rng = np.random.default_rng(seed)
    donor = ids.copy()
    for e in np.unique(ep[ids]):
        j = np.flatnonzero(ep[ids] == e)
        j = j[np.argsort(step[ids[j]], kind="stable")]
        check(len(j) > 1, "Singleton episode: cannot derange")
        donor[j] = ids[np.roll(j, int(rng.integers(1, len(j))))]
    check(np.all(donor != ids), "Fixed point")
    np.testing.assert_array_equal(np.sort(donor), np.sort(ids))
    np.testing.assert_array_equal(ep[donor], ep[ids])
    return donor

def transform(raw, z, key):
    return ((raw-z[key+"_mean"])/z[key+"_std"]).astype(np.float32) @ z[key+"_pca"]

def run(lift, push, results, audit, out):
    l,p = load(lift,"lift"),load(push,"push")
    c=contract(lift,push)
    check(read(results/"contract.json")==c,"Changed source contract")
    mark=read(results/"complete.json")
    check(mark["summary_sha"]==digest(results/"summary.json") and mark["contract_sha"]==digest(results/"contract.json"),"Changed result contract")
    check(read(audit)["status"]=="v12_saved_predictions_replayed","V12 audit required")
    robots=sorted(map(int,np.unique(p["robot"])))
    source=dict(protocol="v12-negative-control-v1", code=digest(Path(__file__)),
                v12_contract=digest(results/"contract.json"),v12_audit=digest(audit),
                scope="lift_to_push",horizon=64,robots=robots,seeds=list(SEEDS),
                controls=["source_pairing_derangement","test_pairing_derangement","test_action_time_reversal"],
                interpretation="Prospective offline falsification, not causal intervention or proof of safety.")
    out.mkdir(parents=True,exist_ok=True)
    cp=out/"contract.json"
    if cp.exists():check(read(cp)==source,"Changed diagnostic contract")
    else:write(cp,source)
    rows=[]
    for r,seed in itertools.product(robots,SEEDS):
        folder=results/"lift_to_push"/f"robot-{r}"/f"h64-s{seed}"
        rec=read(folder/"complete.json")
        check(rec["contract_sha"]==mark["contract_sha"] and rec["robot"]==r and rec["seed"]==seed and rec["horizon"]==64,"Wrong V12 job")
        check(all(digest(folder/n)==h for n,h in rec["hashes"].items()),"Changed original job")
        dest=out/f"robot-{r}"/f"s{seed}"
        dest.mkdir(parents=True,exist_ok=True)
        done=dest/"complete.json"
        if done.exists():
            q=read(done)
            check(q["contract_sha"]==digest(cp) and q["source_sha"]==rec["hashes"]["predictions.npz"] and q["prediction_sha"]==digest(dest/"predictions.npz"),"Changed diagnostic job")
            rows.append(q);continue
        d,tr,va,ca,te,v=split(l,p,r,"lift_to_push")
        with np.load(folder/"predictions.npz",allow_pickle=False) as z:
            for k,a in (("train",tr),("validation",va),("calibration",ca),("test",te),("actual",d["y"][te,1]),("episode",d["episode"][te]),("step",d["step"][te])):
                np.testing.assert_array_equal(z[k],a)
            x=transform(d["x"],z,"x")
            raw=d["a"][:,:576]
            a=transform(raw,z,"a")
            y=d["y"][:,1]
            f=features(x,a,seed)
            factual=(f[te]@z["beta_action"])*SCALE
            np.testing.assert_allclose(factual,z["pred_action"],rtol=2e-5,atol=2e-7)
            trdon=derange(d["episode"],d["step"],tr,1000+seed)
            tedon=derange(d["episode"],d["step"],te,2000+seed)
            train_shuffled=features(x[tr],a[trdon],seed)
            logs=[];best=None
            # Same source validation objective and model class as the aligned fit.
            for lam in LAM:
                beta,it,ok=solve(train_shuffled,y[tr]/SCALE,lam,True)
                loss=float(weights(d["episode"][va])@np.linalg.norm((f[va]@beta)*SCALE-y[va],axis=1))
                logs.append(dict(lam=lam,iterations=it,converged=bool(ok),validation_m=loss))
                if ok and (best is None or loss<best[0]):best=(loss,lam,beta)
            check(best is not None,"No converged negative control")
            rev=raw[te].reshape(-1,64,9)[:,::-1,:].reshape(-1,576)
            preds=dict(blind=z["pred_blind"],aligned=factual,local=z["pred_local"],
                       source_deranged=(f[te]@best[2])*SCALE,
                       test_deranged=(features(x[te],a[tedon],seed)@z["beta_action"])*SCALE,
                       test_reversed=(features(x[te],transform(rev,z,"a"),seed)@z["beta_action"])*SCALE)
            save(dest/"predictions.npz",actual=y[te],episode=d["episode"][te],step=d["step"][te],
                 train=tr,test=te,train_donor=trdon,test_donor=tedon,control_beta=best[2],**preds)
            q=dict(robot=r,seed=seed,source_sha=rec["hashes"]["predictions.npz"],contract_sha=digest(cp),
                   prediction_sha=digest(dest/"predictions.npz"),fits=logs,selected_lambda=best[1],
                   metrics={k:metrics(y[te],val,d["episode"][te]) for k,val in preds.items()})
            write(done,q);rows.append(q)
            print("Negative controls",r,seed,flush=True)
    by={}
    for r in robots:
        subset=[q for q in rows if q["robot"]==r]
        check(len(subset)==len(SEEDS),"Incomplete seed coverage")
        by[str(r)]={}
        for name in subset[0]["metrics"]:
            by[str(r)][name]={}
            for k in ("mean_m","low","high","p95_m","exceed_50mm"):
                vs=[q["metrics"][name][k] for q in subset]
                by[str(r)][name][k]=float(np.mean(vs)) if all(v is not None for v in vs) else None
    contrasts={}
    for name in ("blind","local","source_deranged","test_deranged","test_reversed"):
        contrasts[name]={}
        for k in ("mean_m","low","high","p95_m","exceed_50mm"):
            vals=[q[name][k]-q["aligned"][k] if q[name][k] is not None and q["aligned"][k] is not None else None for q in by.values()]
            contrasts[name][k]=dict(per_robot=dict(zip(by,vals)),
                macro=float(np.mean(vals)) if all(v is not None for v in vals) else None,
                leave_one_robot_out=[float(np.mean(vals[:i]+vals[i+1:])) for i in range(len(vals))] if len(vals)>1 and all(v is not None for v in vals) else None)
    write(out/"report.json",dict(status="negative_controls_complete",jobs=len(rows),by_robot=by,contrasts=contrasts,
          limits="Descriptive only; shared source folds, retrospective outcome strata, no hardware, no counterfactual labels. Derangement may create off-support inputs."))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("lift","push","results","audit","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.lift,a.push,a.results,a.audit,a.out)
