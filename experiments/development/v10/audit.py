"""Replay V10 forecasts and verify held-out coverage with acquisition restricted to source training data."""
import argparse
from pathlib import Path
import numpy as np
from .real_v10 import ARMS, SEEDS, LAM, SCALE, dataset, features, read, check, choose
from .real_v9 import digest, write, scores
from .audit_v9 import transform


def audit(push, lift, results, out):
    p, l = dataset(push, True), dataset(lift)
    cp = results / "contract.json"
    c, done, summary = (read(results / n) for n in
                        ("contract.json", "complete.json", "summary.json"))
    check(c["code_sha"] == digest(Path(__file__).with_name("real_v10.py"))
          and c["push_sha"] == digest(push/"prepared.json")
          and c["lift_sha"] == digest(lift/"prepared.json"), "Source contract mismatch")
    check(c["scopes"] == ["lift_within", "push_to_lift"]
          and c["methods"] == list(ARMS) and c["seeds"] == list(SEEDS)
          and c["lambda_"] == list(LAM)
          and c["initial_labels"] == c["additional_labels"] == 4, "Unexpected V10 design")
    check(done["contract_sha"] == digest(cp)
          and done["summary_sha"] == digest(results/"summary.json"), "Final receipt mismatch")
    robots = sorted(map(int, np.unique(l["robot"])))
    means, total, replayed, max_delta = {}, 0, 0, 0.
    strata, convergence, tail, acquisition = {}, {}, {}, {}
    for scope in c["scopes"]:
        means[scope] = {}
        strata[scope], convergence[scope], tail[scope], acquisition[scope] = {}, {}, {}, {}
        train = l if scope == "lift_within" else p
        trainrobots = sorted(map(int, np.unique(train["robot"])))
        for r in robots:
            v = trainrobots[(trainrobots.index(r)+1)%len(trainrobots)] if r in trainrobots else trainrobots[0]
            if scope == "lift_within":
                d = l
                te = np.flatnonzero(d["robot"] == r)
            else:
                d = {k: np.concatenate((p[k], l[k][l["robot"]==r])) for k in p}
                te = np.arange(len(p["x"]), len(d["x"]))
            tr = np.flatnonzero((train["robot"]!=r)&(train["robot"]!=v))
            va = np.flatnonzero(train["robot"]==v)
            check(min(len(tr),len(va),len(te))>0 and r!=v, "Empty or overlapping physical split")
            root = results/scope/f"robot-{r}"
            mark = read(root/"complete.json")
            check(mark["robot"]==r and mark["validation_robot"]==v
                  and mark["training_robots"]==sorted(map(int,np.unique(d["robot"][tr])))
                  and mark["contract_sha"]==digest(cp), "Fold identity mismatch")
            check(set(mark["hashes"])=={"predictions.npz","records.json","fitlog.json"}
                  and all(digest(root/n)==h for n,h in mark["hashes"].items()), "Corrupt fold")
            records = read(root/"records.json")
            fitlog = read(root/"fitlog.json")
            candidate_rows = [q for q in fitlog if "lambda_" in q]
            candidate = {(q["method"],q["seed"],q["lambda_"]):q for q in candidate_rows}
            expected_candidates = {(a+"_"+k,s,lam) for a in ARMS for k in ("ridge","robust") for s in SEEDS for lam in LAM}
            check(len(candidate)==len(candidate_rows) and set(candidate)==expected_candidates,"Incomplete/duplicate candidate-fit log")
            for q in candidate_rows:
                check(np.isfinite(q["val_scaled"]) and q["val_scaled"]>=0
                      and isinstance(q["converged"],bool) and 0<=q["iterations"]<=40,"Invalid candidate-fit log")
            bin_rows = [q for q in fitlog if "bin" in q]
            bins = {(q["method"],q["seed"],q["bin"]):q for q in bin_rows}
            check(len(bins)==len(bin_rows),"Duplicate motion-bin record")
            expected_bins, selected_nonconverged = set(), []
            motion = np.linalg.norm(d["y"][te],axis=1)
            masks = {"under_5mm":motion<.005,
                     "5_to_20mm":(motion>=.005)&(motion<.02),
                     "at_least_20mm":motion>=.02}
            strata[scope][str(r)] = {}
            tail[scope][str(r)], acquisition[scope][str(r)] = {}, {}
            lookup = {(q["method"],q["seed"],q["episode"]):q["error_m"] for q in records}
            check(len(lookup)==len(records), "Duplicate record")
            total += len(records)
            ep = d["episode"]
            eids, inverse, counts = np.unique(ep[te], return_inverse=True, return_counts=True)
            training_eps = np.unique(ep[tr])
            check(mark["test_windows"]==len(te) and mark["test_episodes"]==len(eids), "Fold count mismatch")
            expected, sums = set(), {}
            with np.load(root/"predictions.npz",allow_pickle=False) as z:
                for k,a in (("train",tr),("validation",va),("test",te),
                            ("episode",ep[te]),("step",d["step"][te]),("actual",d["y"][te])):
                    np.testing.assert_array_equal(z[k],a)
                x = transform(d["x"][te],z["x_mean"],z["x_std"],z["x_pca"])
                a = transform(d["a"][te],z["a_mean"],z["a_std"],z["a_pca"])
                # Independently check normalization against source training rows only.
                train_features = {}
                val_features = {}
                for k in ("x", "a"):
                    train_raw = d[k][tr]
                    np.testing.assert_allclose(z[k+"_mean"], train_raw.mean(0,dtype=np.float64), rtol=1e-7,atol=1e-8)
                    np.testing.assert_allclose(z[k+"_std"], np.maximum(train_raw.std(0,dtype=np.float64),1e-6), rtol=1e-7,atol=1e-8)
                    train_features[k] = transform(train_raw,z[k+"_mean"],z[k+"_std"],z[k+"_pca"])
                    val_features[k] = transform(d[k][va],z[k+"_mean"],z[k+"_std"],z[k+"_pca"])
                local = np.arange(len(tr))
                train_ep = ep[tr]
                sc = scores(train_features["x"],train_features["a"],local,train_ep)
                train_y = d["y"][tr]/SCALE
                val_y = d["y"][va]/SCALE
                def record(method, seed, pred):
                    nonlocal replayed,max_delta
                    original = z[f"pred_{method}_{seed}"]
                    check(np.isfinite(original).all() and original.shape==d["y"][te].shape,"Invalid prediction")
                    np.testing.assert_allclose(original,pred,rtol=2e-4,atol=2e-6)
                    max_delta=max(max_delta,float(np.max(np.abs(original-pred))))
                    replayed+=len(te)
                    error=np.linalg.norm(original-d["y"][te],axis=1)
                    episode_max=np.zeros(len(eids),dtype=error.dtype)
                    np.maximum.at(episode_max,inverse,error)
                    tail[scope][str(r)].setdefault(method,{})[str(seed)] = dict(
                        windows=len(error), episodes=len(eids),
                        p95_m=float(np.quantile(error,.95)),p99_m=float(np.quantile(error,.99)),
                        exceed_20mm=float(np.mean(error>.02)),exceed_50mm=float(np.mean(error>.05)),
                        p95_episode_max_m=float(np.quantile(episode_max,.95)))
                    for label, mask in masks.items():
                        key=(method,seed,label); expected_bins.add(key)
                        q=bins[key]
                        check(q["count"]==int(mask.sum()),"Motion-bin count mismatch")
                        if mask.any():
                            val=float(error[mask].mean())
                            np.testing.assert_allclose(q["error_m"],val,rtol=2e-5,atol=1e-7)
                        else:
                            check(q["error_m"] is None,"Empty motion bin must be null")
                            val=None
                        strata[scope][str(r)].setdefault(method,{}).setdefault(label,[]).append(val)
                    byep=np.bincount(inverse,weights=error)/counts
                    for e,val in zip(eids,byep):
                        key=(method,seed,int(e))
                        expected.add(key)
                        np.testing.assert_allclose(val,lookup[key],rtol=2e-5,atol=1e-7)
                    sums.setdefault(method,[]).extend(byep.tolist())
                record("persistence",0,np.zeros_like(d["y"][te]))
                record("constant_velocity",0,2*d["x"][te,129:132])
                for seed in SEEDS:
                    initial=z[f"initial_{seed}"]
                    e,k=np.unique(ep[initial],return_counts=True)
                    np.testing.assert_array_equal(e,training_eps)
                    check(np.all(k==4) and len(np.unique(initial))==len(initial)
                          and np.isin(initial,tr).all(),"Invalid shared labels")
                    f=features(x,a,seed)
                    ft=features(train_features["x"],train_features["a"],seed)
                    fv=features(val_features["x"],val_features["a"],seed)
                    fvb=features(val_features["x"],val_features["a"],seed,True)
                    selected,replayed_initial,gb=choose(local,train_ep,sc,ft,train_y,seed)
                    np.testing.assert_array_equal(tr[replayed_initial],initial)
                    np.testing.assert_allclose(gb,z[f"gain_beta_{seed}"],rtol=2e-4,atol=2e-5)
                    acquisition[scope][str(r)][str(seed)] = dict(
                        initial_labels=len(initial),arms={})
                    for arm in ARMS:
                        ids=z[f"ids_{arm}_{seed}"]
                        check(len(np.unique(ids))==len(ids) and np.isin(ids,tr).all(),"Training label leakage")
                        if arm in ("full","blind"):
                            np.testing.assert_array_equal(ids,tr)
                        else:
                            e,k=np.unique(ep[ids],return_counts=True)
                            np.testing.assert_array_equal(e,training_eps)
                            check(np.all(k==8) and np.isin(initial,ids).all(),"Unmatched label budget")
                        np.testing.assert_array_equal(tr[selected[arm]],ids,
                            err_msg=f"Acquisition replay mismatch: {scope}/{r}/{seed}/{arm}")
                        acquisition[scope][str(r)][str(seed)]["arms"][arm]=len(ids)
                        g=features(x,a,seed,True) if arm=="blind" else f
                        gv=fvb if arm=="blind" else fv
                        for kind in ("ridge","robust"):
                            method=arm+"_"+kind
                            beta=z[f"beta_{method}_{seed}"]
                            loss,lam=z[f"val_{method}_{seed}"]
                            check(np.isfinite(beta).all() and np.isfinite(loss) and lam in LAM,"Invalid fit")
                            q=candidate[(method,seed,float(lam))]
                            np.testing.assert_allclose(loss,q["val_scaled"],rtol=2e-5,atol=1e-7)
                            actual_val=float(np.linalg.norm(gv@beta-val_y,axis=1).mean())
                            np.testing.assert_allclose(loss,actual_val,rtol=2e-5,atol=1e-7)
                            check(q["val_scaled"]<=min(candidate[(method,seed,k)]["val_scaled"] for k in LAM)+1e-8,
                                  "Nonminimal validation-selected candidate")
                            if not q["converged"]:
                                selected_nonconverged.append(dict(method=method,seed=seed,lambda_=float(lam)))
                            record(method,seed,(g@beta)*SCALE)
            check(expected==set(lookup),"Incomplete record coverage")
            check(expected_bins==set(bins),"Incomplete motion-bin coverage")
            strata[scope][str(r)] = {
                m:{label:(float(np.mean(v)) if all(x is not None for x in v) else None)
                   for label,v in labels.items()}
                for m,labels in strata[scope][str(r)].items()}
            convergence[scope][str(r)] = dict(candidate_fits=len(candidate),
                candidates_not_converged=sum(not q["converged"] for q in candidate_rows),
                selected_not_converged=selected_nonconverged,
                motion_bin_counts={label:int(mask.sum()) for label,mask in masks.items()})
            means[scope][str(r)]={m:float(np.mean(q)) for m,q in sums.items()}
            for m,val in means[scope][str(r)].items():
                np.testing.assert_allclose(val,mark["means_m"][m],rtol=2e-5,atol=1e-7)
                np.testing.assert_allclose(val,summary["per_robot_m"][scope][str(r)][m],rtol=2e-5,atol=1e-7)
            print("Replayed",scope,r,flush=True)
    macro={s:{m:float(np.mean([q[m] for q in rs.values()])) for m in next(iter(rs.values()))}
           for s,rs in means.items()}
    for s,ms in macro.items():
        for m,val in ms.items():
            np.testing.assert_allclose(val,summary["macro_m"][s][m],rtol=2e-5,atol=1e-7)
    contrasts={s:{m:{str(r):rs[str(r)]["gain_robust"]-rs[str(r)][m] for r in robots}
                  for m in ("random_robust","conditional_robust","persistence")}
               for s,rs in means.items()}
    write(out/"audit.json",dict(status="stored_v10_predictions_replayed",records=total,
          replayed_predictions=replayed,max_cpu_delta_m=max_delta,per_robot_m=means,
          macro_m=macro,paired_gain_minus_control_m=contrasts,
          motion_strata_m=strata,convergence=convergence,
          acquisition_replay=acquisition,tail_error_diagnostics=tail,
          limits="Stored factual replay; acquisition scoring replay uses only training rows; no final-model refitting, raw hardware re-execution, or safety validation. Error exceedance cutoffs are descriptive, not certified safety limits."))
    print((out/"audit.json").read_text(),flush=True)


if __name__ == "__main__":
    a=argparse.ArgumentParser()
    for k in ("push","lift","results","out"):
        a.add_argument("--"+k,type=Path,required=True)
    q=a.parse_args()
    audit(q.push,q.lift,q.results,q.out)
