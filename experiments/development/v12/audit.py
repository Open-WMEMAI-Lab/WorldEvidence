"""Recompute V12 prediction and calibration metrics from stored outputs."""
import argparse
from pathlib import Path
import numpy as np
from .real_v12 import (ARMS,SCOPES,HORIZONS,SEEDS,LAM,SCALE,MARGIN,check,read,load,contract,split,weights,metrics,gate_inputs,choose_gate)
from .real_v9 import digest,write,ones
from .real_v10 import features

def transform(a,z,k,tr):
    mu,sd,mat=[z[k+n] for n in ("_mean","_std","_pca")]
    np.testing.assert_allclose(mu,a[tr].mean(0,dtype=np.float64),rtol=1e-8,atol=1e-10)
    np.testing.assert_allclose(sd,np.maximum(a[tr].std(0,dtype=np.float64),1e-6),rtol=1e-8,atol=1e-10)
    return ((a-mu)/sd).astype(np.float32)@mat

def run(lift,push,results,out):
    l,p=load(lift,"lift"),load(push,"push");c=read(results/"contract.json");m=read(results/"complete.json")
    check(c==contract(lift,push) and m["contract_sha"]==digest(results/"contract.json") and m["summary_sha"]==digest(results/"summary.json"),"Result contract mismatch")
    rows=read(results/"summary.json");lookup={(q["scope"],q["robot"],q["horizon"],q["seed"]):q["metrics"] for q in rows}
    robots=sorted(map(int,np.unique(p["robot"])));expected={(scope,r,h,seed) for scope in SCOPES for r in robots for h in HORIZONS for seed in SEEDS}
    check(set(lookup)==expected and len(rows)==len(expected)==m["jobs"],"Incomplete coverage")
    n=0;maxdelta=0.;sensor=[];gatelog=[]
    for scope in SCOPES:
        src=p if scope=="push_within" else l
        for r in robots:
            d,tr,va,ca,te,v=split(src,p,r,scope)
            confidence=np.quantile(d["x"][tr,9],.25);delay=np.quantile(d["x"][tr,10],.75)
            low=d["x"][te,9]<confidence;late=d["x"][te,10]>delay
            strata={"neither":~low&~late,"confidence":low&~late,"delay":~low&late,"both":low&late}
            for h in HORIZONS:
                y=d["y"][:,HORIZONS.index(h)]
                for seed in SEEDS:
                    folder=results/scope/f"robot-{r}"/f"h{h}-s{seed}";q=read(folder/"complete.json")
                    check(q["contract_sha"]==m["contract_sha"] and q["robot"]==r and q["validation_robot"]==v and q["horizon"]==h and q["seed"]==seed and all(digest(folder/k)==z for k,z in q["hashes"].items()),"Job mismatch")
                    check(q["training_robots"]==sorted(map(int,np.unique(d["robot"][tr]))),"Train robots mismatch")
                    fit=read(folder/"fitlog.json");check(len(fit["fits"])==4,"Missing candidates")
                    with np.load(folder/"predictions.npz",allow_pickle=False) as z:
                        for k,val in (("train",tr),("validation",va),("calibration",ca),("test",te),("actual",y[te]),("episode",d["episode"][te]),("step",d["step"][te])):np.testing.assert_array_equal(z[k],val)
                        x=transform(d["x"],z,"x",tr);a=transform(d["a"][:,:9*h],z,"a",tr)
                        pred={};test={"persistence":np.zeros_like(y[te]),"constant_velocity":h/8*d["x"][te,129:132]}
                        for arm in ("blind","action"):
                            f=features(x,a,seed,arm=="blind");pred[arm]=(f@z["beta_"+arm])*SCALE;test[arm]=pred[arm][te]
                            opts=[q for q in fit["fits"] if q["arm"]==arm];check(set(q["lam"] for q in opts)==set(LAM),"Wrong penalty grid")
                            best=min((q for q in opts if q["converged"]),key=lambda q:q["validation_m"])
                            np.testing.assert_allclose(z["val_"+arm],[best["validation_m"],best["lam"]],atol=1e-9,rtol=2e-5)
                            actual_val=weights(d["episode"][va])@np.linalg.norm(pred[arm][va]-y[va],axis=1)
                            np.testing.assert_allclose(actual_val,best["validation_m"],atol=2e-7,rtol=2e-5)
                        rb,th,groups=gate_inputs(d,x,a,tr)
                        np.testing.assert_allclose(rb,z["residual_beta"],rtol=2e-5,atol=2e-7);np.testing.assert_allclose(th,z["thresholds"],rtol=2e-5,atol=2e-7)
                        # Use saved transform-derived thresholds for exact inference; verify recalibration.
                        _,_,groups=gate_inputs(d,x,a,tr,z["residual_beta"],z["thresholds"])
                        for arm,(g,k) in groups.items():
                            alpha,log=choose_gate(pred["blind"][ca],pred["action"][ca],y[ca],d["episode"][ca],g[ca],k)
                            np.testing.assert_array_equal(alpha,z["alpha_"+arm]);np.testing.assert_array_equal(g[te],z["group_"+arm])
                            test[arm]=pred["blind"][te]+alpha[g[te],None]*(pred["action"][te]-pred["blind"][te])
                            gatelog.append(dict(scope=scope,robot=r,horizon=h,seed=seed,arm=arm,alpha=alpha.tolist(),calibration=log))
                        report=lookup[(scope,r,h,seed)];check(report==read(folder/"metrics.json"),"Stored metrics mismatch")
                        errors={}
                        for arm in ARMS:
                            saved=z["pred_"+arm];np.testing.assert_allclose(saved,test[arm],rtol=2e-5,atol=2e-7)
                            maxdelta=max(maxdelta,float(np.max(np.abs(saved-test[arm]))));n+=len(saved)
                            q0=metrics(y[te],saved,d["episode"][te])
                            for k,val in q0.items():
                                if val is None:check(report[arm][k] is None,"Missing stratum mismatch")
                                else:np.testing.assert_allclose(val,report[arm][k],rtol=2e-6,atol=1e-9)
                            errors[arm]=np.linalg.norm(saved-y[te],axis=1)
                        sensor.append(dict(scope=scope,robot=r,horizon=h,seed=seed,thresholds=[float(confidence),float(delay)],strata={k:dict(n=int(j.sum()),errors_m={a:float(e[j].mean(dtype=np.float64)) if j.any() else None for a,e in errors.items()}) for k,j in strata.items()}))
                    print("Replayed",scope,r,h,seed,flush=True)
    def avg(v):return float(np.mean(v)) if v and all(x is not None for x in v) else None
    macro={};contrasts={}
    for scope in SCOPES:
        macro[scope]={};contrasts[scope]={}
        for h in HORIZONS:
            k=str(h);by={}
            for r in robots:
                by[str(r)]={a:{m:avg([lookup[scope,r,h,s][a][m] for s in SEEDS]) for m in ("mean_m","low","high","p95_m","exceed_50mm")} for a in ARMS}
            macro[scope][k]={a:{m:avg([v[a][m] for v in by.values()]) for m in next(iter(by.values()))[a]} for a in ARMS}
            contrasts[scope][k]={c:{r:{m:(v["local"][m]-v[c][m] if v["local"][m] is not None and v[c][m] is not None else None) for m in ("mean_m","low","high")} for r,v in by.items()} for c in ("blind","action","global","motion_only","residual_only","persistence")}
    a=macro["lift_to_push"]["64"];q=a["local"];b=a["blind"];f=a["action"]
    passed=all(v is not None for v in (q["low"],q["high"],b["low"],b["high"])) and q["mean_m"]<min(b["mean_m"],f["mean_m"]) and q["high"]<b["high"] and q["low"]<=b["low"]+MARGIN
    write(out/"audit.json",dict(status="v12_saved_predictions_replayed",jobs=len(rows),prediction_rows=n,max_coordinate_delta_m=maxdelta,macro=macro,contrasts=contrasts,primary_descriptive_pass=bool(passed),limits="Factual forecasts with recorded future actions; no interventions, safety or population inference. Gate calibration is source only. No claim of estimator novelty."))
    write(out/"sensor-strata.json",sensor);write(out/"gate-calibration.json",gatelog)
    print((out/"audit.json").read_text(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("lift","push","results","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();run(a.lift,a.push,a.results,a.out)
