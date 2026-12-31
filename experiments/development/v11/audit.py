"""Recompute V11 acquisition and forecast metrics from stored outputs."""
import argparse
from pathlib import Path
import numpy as np
from .real_v11 import (COHORTS, HORIZONS, SCOPES, SEEDS, ARMS, LAM, SCALE, check,
                       read, load_data, verify_data, contract_code, select)
from .real_v10 import features
from .real_v9 import digest, scores, write


def transform(a,z,prefix,tr):
    mu,sd,mat=[z[prefix+k] for k in ("_mean","_std","_pca")]
    np.testing.assert_allclose(mu,a[tr].mean(0,dtype=np.float64),rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(sd,np.maximum(a[tr].std(0,dtype=np.float64),1e-6),rtol=1e-8,atol=1e-10)
    return ((a-mu)/sd).astype(np.float32)@mat


def run(weak,smooth,results,out):
    wp,sp=verify_data(weak,COHORTS[0]),verify_data(smooth,COHORTS[1])
    w,s=load_data(weak,COHORTS[0]),load_data(smooth,COHORTS[1])
    c=read(results/"contract.json");mark=read(results/"complete.json")
    check(c["code"]==contract_code() and c["weak"]==digest(weak/"prepared.json") and c["smooth"]==digest(smooth/"prepared.json"),"Source mismatch")
    check(mark["contract_sha"]==digest(results/"contract.json") and mark["summary_sha"]==digest(results/"summary.json"),"Result mismatch")
    rows=read(results/"summary.json"); lookup={(q["scope"],q["robot"],q["horizon"],q["seed"]):q["metrics"] for q in rows}
    expected={(scope,r,h,seed) for scope in SCOPES for r in sp["robots"] for h in HORIZONS for seed in SEEDS}
    check(set(lookup)==expected and len(rows)==len(expected)==mark["jobs"],"Incomplete job coverage")
    max_delta=0.; n_pred=0; n_fits=0; per=[]; sensor=[]; coverage=[]
    for scope in SCOPES:
        source=s if scope=="smooth_within" else w
        rs=sorted(map(int,np.unique(source["robot"])))
        for r in sp["robots"]:
            v=rs[(rs.index(r)+1)%len(rs)] if r in rs else rs[0]
            same=scope=="smooth_within"
            d=source if same else {k:np.concatenate((source[k],s[k][s["robot"]==r])) for k in source}
            tr=np.flatnonzero((source["robot"]!=r)&(source["robot"]!=v));va=np.flatnonzero(source["robot"]==v)
            te=np.flatnonzero(source["robot"]==r) if same else np.arange(len(source["x"]),len(d["x"]))
            check(not set(d["robot"][tr])&{r,v},"Robot leakage")
            past=np.linalg.norm(d["x"][tr,129:132],axis=1)
            confidence=float(np.quantile(d["x"][tr,9],.25));delay=float(np.quantile(d["x"][tr,10],.75))
            low=d["x"][te,9]<confidence;late=d["x"][te,10]>delay
            groups={"neither":~low&~late,"low_confidence":low&~late,"high_delay":~low&late,"both":low&late}
            for h in HORIZONS:
                y=d["y"][:,HORIZONS.index(h)];ep=d["episode"][te];actual=y[te]
                mag=np.linalg.norm(actual,axis=1);bins={"low":mag<.005,"medium":(mag>=.005)&(mag<.02),"high":mag>=.02}
                for seed in SEEDS:
                    folder=results/scope/f"robot-{r}"/f"h{h}-s{seed}"
                    m=read(folder/"complete.json")
                    check(m["contract_sha"]==mark["contract_sha"] and m["test_robot"]==r and m["validation_robot"]==v and m["horizon"]==h and m["seed"]==seed,"Job identity mismatch")
                    check(m["training_robots"]==sorted(map(int,np.unique(source["robot"][tr]))) and all(digest(folder/n)==z for n,z in m["hashes"].items()),"Job receipt mismatch")
                    fit=read(folder/"fits.json");check(len(fit)==2*(len(ARMS)+1),"Missing fit log");n_fits+=len(fit)
                    metrics=read(folder/"metrics.json");check(metrics==lookup[(scope,r,h,seed)],"Summary differs from job")
                    with np.load(folder/"predictions.npz",allow_pickle=False) as z:
                        for k,a0 in (("train",tr),("validation",va),("test",te),("actual",actual),("episode",ep),("step",d["step"][te])):
                            np.testing.assert_array_equal(z[k],a0)
                        x=transform(d["x"],z,"x",tr);a=transform(d["a"][:,:9*h],z,"a",tr)
                        cond=scores(x,a,tr,d["episode"])["conditional"];ids=select(tr,d["episode"],past,cond,seed)
                        # Independently verify each rank-quartile budget, not just
                        # total selected counts or agreement with the selection function.
                        rng=np.random.default_rng(seed)
                        groups0=np.split(np.arange(len(tr)),np.flatnonzero(np.diff(d["episode"][tr]))+1)
                        coverage_counts={arm:0 for arm in ("balanced_random","balanced_conditional")}
                        check(np.array_equal(ids["balanced_blind"],ids["balanced_conditional"]),"Blind labels differ")
                        selected_masks={}
                        for arm in coverage_counts:
                            mask=np.zeros(len(tr),dtype=bool)
                            mask[np.searchsorted(tr,ids[arm])]=True
                            selected_masks[arm]=mask
                        for g0 in groups0:
                            perm=rng.permutation(g0)
                            ranked=perm[np.argsort(past[perm],kind="stable")]
                            for block in np.array_split(ranked,4):
                                # Advance RNG in the exact prespecified tie-breaking order.
                                rng.permutation(block)
                                for arm,mask in selected_masks.items():
                                    check(int(mask[block].sum())==2,"Unbalanced motion quartile: "+arm)
                                    coverage_counts[arm]+=1
                        f=features(x,a,seed);err_by={};data_quality={}
                        for arm in ("persistence","constant_velocity",*ARMS,"random_ridge"):
                            if arm=="persistence":pred=np.zeros_like(actual)
                            elif arm=="constant_velocity":pred=h/8*d["x"][te,129:132]
                            else:
                                idx=ids["random" if arm=="random_ridge" else arm]
                                np.testing.assert_array_equal(z["ids_"+arm],idx)
                                local=np.searchsorted(tr,idx)
                                np.testing.assert_array_equal(tr[local],idx)
                                _,counts=np.unique(d["episode"][idx],return_counts=True)
                                if arm!="full":check(len(counts)==len(np.unique(d["episode"][tr])) and np.all(counts==8),"Per-episode label budget changed")
                                selected_motion=np.linalg.norm(y[idx],axis=1)
                                data_quality[arm]=dict(labels=len(idx),mean_observed_history_motion_m=float(past[local].mean()),mean_conditional_score=float(cond[local].mean()),retrospective_target_motion_m=float(selected_motion.mean()),retrospective_high_motion_fraction=float(np.mean(selected_motion>=.02)),retrospective_low_motion_fraction=float(np.mean(selected_motion<.005)))
                                g=features(x,a,seed,True) if arm=="balanced_blind" else f
                                beta=z["beta_"+arm];val=z["val_"+arm]
                                options=[q for q in fit if q["arm"]==arm and q["converged"]]
                                check(options and set(q["lambda_"] for q in fit if q["arm"]==arm)==set(LAM),"Invalid candidates")
                                chosen=min(options,key=lambda q:q["val_scaled"])
                                np.testing.assert_allclose(val,[chosen["val_scaled"],chosen["lambda_"]],rtol=1e-7,atol=1e-8)
                                np.testing.assert_allclose(float(np.linalg.norm(g[va]@beta-y[va]/SCALE,axis=1).mean()),val[0],rtol=2e-5,atol=2e-7)
                                pred=(g[te]@beta)*SCALE
                            saved=z["pred_"+arm]
                            np.testing.assert_allclose(saved,pred,rtol=2e-5,atol=2e-7)
                            max_delta=max(max_delta,float(np.max(np.abs(saved-pred))));n_pred+=len(pred)
                            err=np.linalg.norm(saved-actual,axis=1);err_by[arm]=err
                            q=metrics[arm]
                            np.testing.assert_allclose(q["episode_mean_m"],np.mean([err[ep==e].mean() for e in np.unique(ep)]),atol=1e-8,rtol=2e-6)
                            np.testing.assert_allclose(q["p95_m"],np.quantile(err,.95),atol=1e-8,rtol=2e-6)
                            np.testing.assert_allclose(q["exceed_50mm"],np.mean(err>.05),atol=1e-12)
                            for b,j in bins.items():
                                check(q["strata"][b]["n"]==int(j.sum()),"Motion count differs")
                                if j.any():np.testing.assert_allclose(q["strata"][b]["error_m"],err[j].mean(),atol=1e-8,rtol=2e-6)
                                else:check(q["strata"][b]["error_m"] is None,"Empty stratum mismatch")
                        per.append(dict(scope=scope,robot=r,horizon=h,seed=seed,metrics=metrics))
                        coverage.append(dict(scope=scope,robot=r,horizon=h,seed=seed,arms=data_quality,rank_quartiles_verified=coverage_counts))
                        sensor.append(dict(scope=scope,robot=r,horizon=h,seed=seed,thresholds=[confidence,delay],
                            groups={k:dict(n=int(j.sum()),errors_m={a:float(e[j].mean()) if j.any() else None for a,e in err_by.items()}) for k,j in groups.items()}))
                    print("Verified",scope,r,h,seed,flush=True)
    def avg(vals):
        return float(np.mean(vals)) if vals and all(v is not None for v in vals) else None
    macro={};contrasts={};factorial={}
    for scope in SCOPES:
        macro[scope]={};contrasts[scope]={};factorial[scope]={}
        for h in HORIZONS:
            sub=[q for q in per if q["scope"]==scope and q["horizon"]==h]
            armnames=list(sub[0]["metrics"])
            byrobot={}
            for r in sp["robots"]:
                rr=[q["metrics"] for q in sub if q["robot"]==r]
                byrobot[str(r)]={a:{"mean_m":avg([q[a]["episode_mean_m"] for q in rr]),
                    "p95_m":avg([q[a]["p95_m"] for q in rr]),
                    "exceed_50mm":avg([q[a]["exceed_50mm"] for q in rr]),
                    **{b:avg([q[a]["strata"][b]["error_m"] for q in rr]) for b in ("low","medium","high")}} for a in armnames}
            macro[scope][str(h)]={a:{k:avg([v[a][k] for v in byrobot.values()]) for k in next(iter(byrobot.values()))[a]} for a in armnames}
            contrasts[scope][str(h)]={r:{k:(q["balanced_conditional"][k]-q["random"][k] if q["balanced_conditional"][k] is not None and q["random"][k] is not None else None) for k in ("mean_m","low","high")} for r,q in byrobot.items()}
            # Prespecified descriptive factorial contrasts on the same robots.
            pairs=(("balanced_conditional","balanced_random"),("balanced_conditional","conditional"),
                   ("balanced_random","random"),("conditional","random"),
                   ("balanced_conditional","balanced_blind"),("random","random_ridge"))
            factorial[scope][str(h)]={}
            for left,right in pairs:
                paired={r:{k:(q[left][k]-q[right][k] if q[left][k] is not None and q[right][k] is not None else None)
                          for k in ("mean_m","low","high","p95_m","exceed_50mm")} for r,q in byrobot.items()}
                keys=list(next(iter(paired.values())))
                factorial[scope][str(h)][left+"_minus_"+right]=dict(
                    per_robot=paired, macro={k:avg([q[k] for q in paired.values()]) for k in keys},
                    robots_lower={k:sum(q[k] is not None and q[k]<0 for q in paired.values()) for k in keys})

    p=contrasts["weak_to_smooth"]["64"]
    delta={k:avg([q[k] for q in p.values()]) for k in ("mean_m","low","high")}
    passed=all(v is not None for v in delta.values()) and delta["mean_m"]<0 and delta["high"]<0 and delta["low"]<=.0005
    write(out/"audit.json",dict(status="v11_saved_forecasts_replayed",jobs=len(per),candidate_fits=n_fits,
        prediction_rows=n_pred,max_coordinate_delta_m=max_delta,macro=macro,per_robot_contrasts=contrasts,
        primary_delta_m=delta,primary_descriptive_pass=bool(passed),source_contract_sha=mark["contract_sha"],
        limitations="No population significance, causal action effects, or safety claim. Sensor bins are descriptive recorded camera metadata; missing bins are not imputed."))
    write(out/"sensor-strata.json",sensor)
    write(out/"selection-composition.json",coverage)
    write(out/"factorial-contrasts.json",factorial)
    print((out/"audit.json").read_text(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("weak","smooth","results","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.weak,a.smooth,a.results,a.out)
