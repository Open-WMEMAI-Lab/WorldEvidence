"""Generate versioned physical rollouts and evaluate evidence-conditioned decisions."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import numpy as np
from .protocol import (VERSION, SPLITS, PROBES, PLANS, BUDGETS, GOAL_NAMES,
                       RESOLUTION, HORIZON, worlds, goals, utilities)
from .physics import FetchWorld
from .oracle import evaluate

def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    os.replace(tmp,path)

def save(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with open(tmp,"wb") as f:
        np.savez_compressed(f,**arrays)
    os.replace(tmp,path)

def collect_context(split, seed, out):
    stem = f"{split}-{seed}"
    public = out/"observations"/(stem+".npz")
    private = out/"evaluator"/(stem+".npz")
    marker = out/"records"/(stem+".json")
    if marker.exists():
        r = json.loads(marker.read_text())
        if not public.exists() or not private.exists() or sha(public)!=r["public_sha"] or sha(private)!=r["evaluator_sha"]:
            raise RuntimeError(f"Corrupt or incomplete existing shard: {stem}")
        return r
    # Row permutations are for bookkeeping only, not cryptographic secrecy.
    # Public context identifiers and split labels are available to all methods.
    params = worlds(split)[np.random.default_rng(seed).permutation(4)]
    trajectories = []
    for mass, friction in params:
        env = FetchWorld(float(mass),float(friction))
        try:
            runs = [env.rollout(seed,p) for p in PLANS]
            # Full reset/replay for a contact-bearing policy in every world.
            duplicate = env.rollout(seed,"x_long")
            original = runs[PLANS.index("x_long")]
            for field in ("q","a","raw","contact","contact_friction"):
                if not np.array_equal(duplicate[field],original[field],equal_nan=True):
                    raise RuntimeError(f"Non-deterministic replay: {stem}, {field}")
            for r in runs:
                if not np.array_equal(r["q"][0],runs[0]["q"][0]):
                    raise RuntimeError("Reset observation changed across plans")
            trajectories.append(runs)
        finally:
            env.close()
    def stack(field):
        return np.stack([np.stack([r[field] for r in rs]) for rs in trajectories])
    q, a, raw = stack("q"), stack("a"), stack("raw")
    contact, cf = stack("contact"), stack("contact_friction")
    if not np.isfinite(raw).all():
        raise RuntimeError("Nonfinite raw physical observation")
    # Check that initial quantized observations match across physical regimes.
    if not np.all(q[:,0,0]==q[0,0,0]):
        raise RuntimeError(f"Initial quantized context not matched: {stem}")
    target = goals(q[0,0,0])
    u, success = utilities(raw[:,:,-1,3:6],target)
    probe_indices = [PLANS.index(p) for p in PROBES]
    pq, pa = q[:,probe_indices], a[:,probe_indices]
    results = []
    for j,p in enumerate(PROBES):
        previous = None
        for k in BUDGETS:
            for metric, tensor in (("utility",u),("success",success.astype(float))):
                ev = evaluate(pq[:,j],pa[:,j],tensor,k)
                if metric=="utility":
                    if previous is not None and np.any(ev["bayes"] < previous-1e-12):
                        raise RuntimeError("Nested evidence monotonicity failed")
                    previous = ev["bayes"]
                for g, name in enumerate(GOAL_NAMES):
                    results.append(dict(probe=p,budget=k,goal=name,metric=metric,
                                        classes=ev["classes"],
                                        privileged=float(ev["privileged"][g]),
                                        bayes=float(ev["bayes"][g]),
                                        evidence_deficit=float(ev["evidence_deficit"][g])))
    # All test branch outcomes and ground truth are evaluator-only.
    # Do not provide the entire test context cohort to a learner at once.
    save(public, probe_q=pq, probe_a=pa, goal_xy=target)
    save(private, params=params, plan_q=q, plan_a=a, raw=raw,
         utility=u, success=success, contact=contact, contact_friction=cf)
    # Record diagnostics separately from task outcomes.
    terminal = raw[:,:,-1,3:6]
    max_spread = float(np.max(np.linalg.norm(terminal[:,None]-terminal[None,:],axis=-1)))
    friction_samples = np.isfinite(cf)
    if not friction_samples.any():
        raise RuntimeError("No object/table contact observed")
    for w in range(len(params)):
        actual = cf[w][np.isfinite(cf[w])]
        if not len(actual) or not np.allclose(actual,params[w,1],atol=1e-6):
            raise RuntimeError(f"Effective table contact friction differs from intervention: {stem}")
    result = dict(split=split,seed=seed,worlds=len(params),public_sha=sha(public),
                  evaluator_sha=sha(private),max_terminal_spread_m=max_spread,
                  max_object_displacement_m=float(np.max(np.linalg.norm(raw[:,:,-1,3:6]-raw[:,:,0,3:6],axis=-1))),
                  robot_object_contact_pairs=int(contact.sum()),results=results)
    write_json(marker,result)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--contexts",type=int,default=2,help="Contexts per split; 2 is a physics pilot, not a paper.")
    ap.add_argument("--splits",nargs="+",choices=list(SPLITS),default=list(SPLITS))
    args=ap.parse_args()
    if not 1<=args.contexts<=10000 or len(set(args.splits))!=len(args.splits):
        ap.error("Invalid contexts or duplicate splits")
    out=args.out
    for sub in ("observations","evaluator","records"):
        (out/sub).mkdir(parents=True,exist_ok=True)
    commit=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True)
    if commit.returncode:
        raise RuntimeError("Run from a versioned repository checkout")
    dirty=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True)
    if dirty.strip():
        raise RuntimeError("Tracked source is modified; commit changes before collection")
    contract=dict(protocol=VERSION,git_commit=commit.stdout.strip(),
                  packages={p:md.version(p) for p in ("numpy","gymnasium","gymnasium-robotics","mujoco")},
                  python=platform.python_version(),platform=platform.platform(),
                  resolution_m=RESOLUTION,horizon=HORIZON,budgets=BUDGETS,
                  probes=PROBES,plans=PLANS,goals=GOAL_NAMES,
                  splits={s:SPLITS[s] for s in args.splits},contexts=args.contexts)
    contract=json.loads(json.dumps(contract))
    path=out/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=contract:
        raise RuntimeError("Existing run has a different contract; use a new output directory")
    write_json(path,contract)
    records=[]
    started=time.monotonic()
    for split in args.splits:
        for seed in range(SPLITS[split][0],SPLITS[split][0]+args.contexts):
            r=collect_context(split,seed,out)
            records.append(r)
            print(split,seed,"spread_m",round(r["max_terminal_spread_m"],4),flush=True)
    write_json(out/"complete.json",dict(contexts=len(records),worlds=sum(r["worlds"] for r in records),
               elapsed_seconds=time.monotonic()-started,manifest_sha=sha(path)))
if __name__=="__main__":
    main()
