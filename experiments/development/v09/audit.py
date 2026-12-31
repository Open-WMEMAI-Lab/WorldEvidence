"""Audit original V9 archives without retraining or changing experimental results."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from .real_v9 import BUDGET, HORIZONS, LAMBDAS, METHODS, SEEDS, basis, digest, write, window_steps

NAMES = ("worldevidence-real-v9-data.zip", "worldevidence-real-v9-checkpoint.zip",
         "worldevidence-real-v9-results.zip")
ALL = ("persistence", *METHODS)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(p):
    return json.loads(p.read_text())


def locate(roots, name):
    paths = sorted({p.resolve() for root in roots for p in root.rglob(name) if p.is_file()})
    require(paths, f"Attach the original ZIP: {name}")
    hashes = {digest(p) for p in paths}
    require(len(hashes) == 1, f"Conflicting copies of {name}")
    return paths[0]


def unpack(p, dest):
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(p) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        require(len(names) == len(set(names)), f"Duplicate ZIP members: {p.name}")
        for n in names:
            target = dest / n
            require(not Path(n).is_absolute() and ".." not in Path(n).parts
                    and target.resolve().is_relative_to(dest.resolve()), "Unsafe ZIP member")
        require(z.testzip() is None, f"ZIP CRC failed: {p.name}")
        for n in names:
            q = dest / n
            q.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as src, q.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return names


def transform(x, mean, sd, mat):
    require(np.isfinite(mean).all() and np.isfinite(sd).all() and np.all(sd > 0)
            and np.isfinite(mat).all(), "Invalid frozen transform")
    return ((x - mean) / sd).astype(np.float32) @ mat


def run(roots, scratch, out, member_root=None):
    data, final, checkpoint = [scratch/n for n in ("data","final","checkpoint")]
    for dest in (data, final, checkpoint):
        require(not dest.exists(), f"Use a new scratch directory: {dest}")
    if member_root is None:
        paths = {n: locate(roots, n) for n in NAMES}
        archives = {n: dict(bytes=p.stat().st_size, sha256=digest(p)) for n,p in paths.items()}
        expected = load(Path(__file__).resolve().parent.parent/"artifacts/v9-original-archives.json")
        require(archives == expected, "Original archive identity mismatch")
        unpack(paths[NAMES[0]], data)
        fn = set(unpack(paths[NAMES[2]], final))
        cn = set(unpack(paths[NAMES[1]], checkpoint))
        require(cn <= fn, "Checkpoint has members missing from final")
        for n in cn:
            require(digest(final/n) == digest(checkpoint/n), f"Checkpoint differs: {n}")
        recovery_mode = "exact_original_archives"
    else:
        expected = load(Path(__file__).resolve().parent.parent/"artifacts/v9-original-members.json")
        archives = {}
        for group, dest in (("data", data), ("results", final)):
            for name, v in expected[group].items():
                src = member_root/group/name
                require(src.is_file() and src.stat().st_size == v["bytes"] and digest(src) == v["sha256"],
                        f"Original scientific member missing or changed: {group}/{name}")
                target = dest/name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                require(digest(target) == v["sha256"], f"Copy mismatch: {name}")
        recovery_mode = "exact_original_members_not_archive_containers"
    
    prep, bound = load(data/"prepared.json"), load(data/"episode-boundaries.json")
    contract, complete, summary = (load(final/n) for n in ("contract.json","complete.json","summary.json"))
    require(prep["contract"]["dataset"] == "trifinger-cube-push-real-mixed-v0"
            and prep["contract"]["boundary_policy"] == "publisher-timeouts-v2", "Wrong dataset contract")
    require(digest(data/"publisher-dataset.yaml") == prep["contract"]["publisher_manifest_sha"], "Publisher manifest mismatch")
    require(digest(data/"windows.npz") == prep["windows_sha"] and
            digest(data/"episode-boundaries.json") == prep["boundary_sha"], "Prepared bytes mismatch")
    require(bound["status"] == "validated" and contract["prepared_sha"] == digest(data/"prepared.json"), "Unvalidated source")
    require(contract["code_sha"] == prep["contract"]["code_sha"] == digest(Path(__file__).with_name("real_v9.py")),
            "Wrong original V9 source")
    require(prep["contract"]["boundary_code_sha"] == digest(Path(__file__).with_name("trifinger_episodes.py")), "Wrong boundary code")
    require(complete["status"] == "physical_robot_offline_factual_evaluation"
            and complete["contract_sha"] == digest(final/"contract.json")
            and complete["summary_sha"] == digest(final/"summary.json"), "Incomplete final receipt")
    require(contract["methods"] == list(METHODS) and contract["seeds"] == list(SEEDS)
            and contract["horizons"] == list(HORIZONS) and contract["lambdas"] == list(LAMBDAS)
            and contract["label_budget_per_episode"] == BUDGET, "Wrong fit contract")
    with np.load(data/"windows.npz", allow_pickle=False) as z:
        d = {k:z[k] for k in z.files}
    ep, robot, step, y = (d[k] for k in ("episode","robot","step","y"))
    n = len(ep)
    require(n == prep["windows"] and d["x"].shape == (n,186)
            and d["a"].shape == (n,144) and y.shape == (n,3,3), "Wrong window schema")
    require(all(np.isfinite(a).all() for a in d.values()), "Nonfinite stored windows")
    require(len(np.unique(np.column_stack((ep,step)),axis=0)) == n, "Duplicate physical windows")
    require(len(bound["spans"]) == prep["episodes"], "Episode inventory mismatch")
    included = {s["episode"]:s for s in bound["spans"] if s["status"]=="included"}
    require(set(included) == set(map(int,np.unique(ep))), "Included episode mismatch")
    for i,s in included.items():
        mask = ep == i
        require(np.all(robot[mask] == s["robot"]), "Episode robot mismatch")
        np.testing.assert_array_equal(step[mask], window_steps(s["rows"]))
    robots = sorted(map(int,np.unique(robot)))
    require(robots == complete["robots"], "Robot inventory mismatch")
    require(prep["robots"] == {str(r):int(len(np.unique(ep[robot==r]))) for r in robots}, "Robot episode counts mismatch")
    require(contract["folds"] == [dict(test=r,validation=robots[(i+1)%len(robots)]) for i,r in enumerate(robots)], "Fold design differs")

    means, diagnostics, total = {}, {}, 0
    max_delta = 0.
    for fold in contract["folds"]:
        r,v = fold["test"],fold["validation"]
        root = final/f"robot-{r}"
        mark = load(root/"complete.json")
        require(mark["test_robot"] == r and mark["validation_robot"] == v
                and mark["contract_sha"] == digest(final/"contract.json")
                and mark["predictions_sha"] == digest(root/"predictions.npz")
                and mark["records_sha"] == digest(root/"records.json"), "Fold receipt mismatch")
        tr,va,te = (np.flatnonzero(mask) for mask in ((robot!=r)&(robot!=v), robot==v, robot==r))
        require(mark["train_robots"] == sorted(map(int,np.unique(robot[tr]))), "Train robot inventory differs")
        records = load(root/"records.json")
        row = {(q["method"],q["seed"],q["episode"]):q for q in records}
        require(len(row)==len(records) and all(q["robot"]==r for q in records), "Duplicate/invalid episode record")
        total += len(records)
        means[str(r)] = {}
        diagnostics[str(r)] = {}
        eids = np.unique(ep[te])
        with np.load(root/"predictions.npz",allow_pickle=False) as z:
            for k,a in (("tr",tr),("validation",va),("test",te),("episode",ep[te]),
                        ("step",step[te]),("actual",y[te]),("position",d["position"][te])):
                np.testing.assert_array_equal(z[k],a)
            # Saved transformations are applied to the original held-out covariates.
            x = transform(d["x"][te], z["x_mean"],z["x_std"],z["x_pca"])
            # Descriptive sensor omission: replace one current and history block
            # by training means. This is not a measured physical disturbance.
            q = np.r_[np.arange(9,11), np.arange(102,104)]
            masked = d["x"][te].copy()
            masked[:,q] = z["x_mean"][q]
            xm = transform(masked,z["x_mean"],z["x_std"],z["x_pca"])
            a = {h:transform(d["a"][te,:9*h],z[f"a_{h}_mean"],z[f"a_{h}_std"],z[f"a_{h}_pca"]) for h in HORIZONS}
            expected = set()
            for method in ALL:
                clean, omit, action_zero = [], [], []
                for seed in ((0,) if method=="persistence" else SEEDS):
                    pred = z[f"prediction_{method}_{seed}"]
                    require(pred.shape==y[te].shape and np.isfinite(pred).all(), "Invalid prediction shape")
                    if method=="persistence":
                        np.testing.assert_array_equal(pred,np.zeros_like(pred))
                        masked_pred = zero_pred = pred
                    else:
                        ids = z[f"ids_{method}_{seed}"]
                        require(len(np.unique(ids))==len(ids) and np.isin(ids,tr).all(),"Training subset leaks")
                        if method in ("full","blind"):
                            np.testing.assert_array_equal(ids,tr)
                        else:
                            e,c = np.unique(ep[ids],return_counts=True)
                            np.testing.assert_array_equal(e,np.unique(ep[tr]))
                            require(np.all(c==BUDGET),"Unmatched per-episode budget")
                        replay, pm, pz = [], [], []
                        for h in HORIZONS:
                            beta = z[f"beta_{method}_{seed}_{h}"]
                            loss, lam = z[f"validation_{method}_{seed}_{h}"]
                            require(np.isfinite(beta).all() and np.isfinite(loss) and lam in LAMBDAS,"Invalid saved fit")
                            blind = method=="blind"
                            replay.append(basis(x,a[h],seed,blind)@beta)
                            pm.append(basis(xm,a[h],seed,blind)@beta)
                            pz.append(basis(x,np.zeros_like(a[h]),seed,blind)@beta)
                        replay = np.stack(replay,axis=1)
                        np.testing.assert_allclose(replay,pred,rtol=2e-4,atol=2e-5)
                        max_delta = max(max_delta,float(np.max(np.abs(replay-pred))))
                        masked_pred,zero_pred = np.stack(pm,axis=1),np.stack(pz,axis=1)
                    err = np.linalg.norm(pred-y[te],axis=-1)
                    em = np.linalg.norm(masked_pred-y[te],axis=-1)
                    ez = np.linalg.norm(zero_pred-y[te],axis=-1)
                    for e in eids:
                        key = (method,seed,int(e))
                        expected.add(key)
                        m = ep[te]==e
                        val = err[m].mean(0)
                        np.testing.assert_allclose(val,row[key]["error_m"],rtol=2e-5,atol=1e-7)
                        clean.append(val)
                        omit.append(em[m].mean(0))
                        action_zero.append(ez[m].mean(0))
                means[str(r)][method] = np.mean(clean,axis=0).tolist()
                diagnostics[str(r)][method] = dict(clean_m=means[str(r)][method],
                     confidence_delay_omitted_m=np.mean(omit,axis=0).tolist(),
                     whitened_action_zero_m=np.mean(action_zero,axis=0).tolist())
                np.testing.assert_allclose(means[str(r)][method],summary["per_robot_mean_error_m"][str(r)][method],
                                           rtol=2e-5,atol=1e-7)
            require(expected==set(row),"Incomplete episode/seed coverage")
        print("Audited held-out robot",r,flush=True)
    require(total==complete["records"],"Record count mismatch")
    contrasts = {}
    for control in ("random","marginal","context","full","blind","persistence"):
        delta = {str(r):means[str(r)]["conditional"][-1]-means[str(r)][control][-1] for r in robots}
        original = summary["contrasts"][control]
        for r in delta:
            np.testing.assert_allclose(delta[r],original["per_robot_m"][r],rtol=2e-5,atol=1e-7)
        np.testing.assert_allclose(np.mean(list(delta.values())),original["mean_robot_difference_m"],rtol=2e-5,atol=1e-7)
        contrasts[control] = dict(per_robot_m=delta, mean_robot_difference_m=float(np.mean(list(delta.values()))))
    report = dict(status="stored_v9_replayed", archives=archives, recovery_mode=recovery_mode, source=prep, records=total,
                  max_cpu_prediction_delta_m=max_delta, per_robot_mean_error_m=means, contrasts=contrasts,
                  descriptive_input_omission=diagnostics,
                  limitations="Stored factual predictions, not raw publisher reconstruction, new hardware deployment, counterfactual validation or a physical sensor-noise experiment. Zeroing whitened actions is a feature intervention, not a zero torque command. Held-out results were already used in V9.")
    write(out/"audit.json",report)
    write(out/"v9-archive-manifest.json",archives)
    print(json.dumps(dict(records=total,robots=robots,contrasts=contrasts,max_cpu_prediction_delta_m=max_delta),indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,action="append",default=[])
    p.add_argument("--members",type=Path,help="Verified original member tree when Kaggle extracted ZIPs")
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not a.root and a.members is None: p.error("--root or --members required")
    run(a.root,a.scratch,a.out,a.members)


if __name__=="__main__":
    main()
