"""Explore controller and task calibration using new development contexts, official FetchPush-v4 physics and the finite-world oracle."""
import argparse
import hashlib
import importlib.metadata as md
import json
import subprocess
from pathlib import Path
import numpy as np
from .physics import FetchWorld
from .protocol import quantize, decode, worlds
from .oracle import evaluate

H = 72
BUDGETS = (0, 24, 40, 56, 72)
DIRECTIONS = ((1,0), (-1,0), (0,1), (0,-1))
# Travel refers to intended displacement, not observed displacement.
PLANS = [(0,0,0.,0.)] + [(x,y,s,v) for x,y in DIRECTIONS
                         for s in (.02,.06,.10,.14) for v in (.35,.85)]
PROBES = [0, PLANS.index((1,0,.10,.85)), PLANS.index((0,1,.10,.85))]
OFFSETS = np.array([(0.,0.)]+[(x*r,y*r) for x,y in DIRECTIONS
                              for r in (.04,.08,.12,.16,.20)])

def action(plan, t, q0, q):
    x,y,travel,speed = plan
    if speed == 0 or t >= 56:
        return np.zeros(4)
    direction = np.array([x,y], dtype=float)
    start, current = decode(q0), decode(q)
    obj = start[3:6]
    behind = obj[:2] - .09*direction
    end = obj[:2] + (travel-.045)*direction
    if t < 8:
        target = np.r_[start[:2], obj[2]+.15]
    elif t < 16:
        target = np.r_[behind, obj[2]+.15]
    elif t < 24:
        target = np.r_[behind, obj[2]+.005]
    elif t < 48:
        target = np.r_[end, obj[2]+.005]
    else:
        target = np.r_[end, obj[2]+.15]
    limit = speed if 24 <= t < 48 else 1.
    return np.r_[np.clip((target-current[:3])/.05, -limit, limit), 0.]

def rollout(w, seed, plan):
    obs,_ = w.env.reset(seed=seed)
    qs, acts = [quantize(obs)], []
    raw = [np.array(obs["observation"][:6], dtype=float)]
    robot, table, fric = [], [], []
    for t in range(H):
        a = action(plan,t,qs[0],qs[-1])
        obs,_,term,trunc,_ = w.env.step(a)
        if term or trunc: raise RuntimeError("Premature episode end")
        qs.append(quantize(obs)); acts.append(a)
        raw.append(np.array(obs["observation"][:6], dtype=float))
        rc, tc, fc = 0,0,[]
        for c in w.data.contact[:w.data.ncon]:
            pair = {int(c.geom1),int(c.geom2)}
            if w.object_geom in pair and pair & w.robot_geoms: rc += 1
            if pair == {w.object_geom,w.table_geom}:
                tc += 1; fc.append(float(c.friction[0]))
        robot.append(rc); table.append(tc); fric.append(np.mean(fc) if fc else np.nan)
    arr = dict(q=np.stack(qs), a=np.stack(acts), raw=np.stack(raw),
               robot=np.array(robot), table=np.array(table), friction=np.array(fric))
    if not np.isfinite(arr["raw"]).all(): raise RuntimeError("Nonfinite physics")
    f=arr["friction"][np.isfinite(arr["friction"])]
    if len(f) and not np.allclose(f,w.parameters[1],atol=1e-6):
        raise RuntimeError("Contact coefficient mismatch")
    return arr

def context(seed, split="train"):
    rows=[]; table_centers=[]; table_sizes=[]
    for mass,friction in worlds(split):
        w=FetchWorld(float(mass),float(friction))
        try:
            rs=[rollout(w,seed,p) for p in PLANS]
            repeat=rollout(w,seed,PLANS[PROBES[1]])
            for key in repeat:
                if not np.array_equal(repeat[key],rs[PROBES[1]][key],equal_nan=True):
                    raise RuntimeError("Reset/replay mismatch")
            if not all(np.array_equal(r["q"][0],rs[0]["q"][0]) for r in rs):
                raise RuntimeError("Initial reset mismatch")
            rows.append(rs)
            table_centers.append(w.data.geom_xpos[w.table_geom].copy())
            table_sizes.append(w.model.geom_size[w.table_geom].copy())
        finally:
            w.close()
    arrays={k:np.stack([[r[k] for r in rs] for rs in rows]) for k in rows[0][0]}
    q,a,raw=arrays["q"],arrays["a"],arrays["raw"]
    if not np.all(q[:,:,0] == q[0,0,0]): raise RuntimeError("Unmatched initial context")
    if not np.allclose(table_centers,table_centers[0]) or not np.allclose(table_sizes,table_sizes[0]):
        raise RuntimeError("Unmatched table geometry")
    goals=decode(q[0,0,0])[3:5]+OFFSETS
    xyz=raw[:,:,-1,3:6]
    # Support is actual final table contact, plus centre within table footprint.
    # Support criterion for the simulated table task.
    supported=(arrays["table"][:,:,-1]>0)&np.all(
        np.abs(xyz[:,:,:2]-np.array(table_centers[0])[:2]) <= np.array(table_sizes[0])[:2],axis=-1)
    dist=np.linalg.norm(xyz[:,:,None,:2]-goals,axis=-1)
    utility=np.maximum(0,1-dist/.20)*supported[...,None]
    success=((dist<=.03)&supported[...,None]).astype(float)
    values=[]
    for p in PROBES:
        for k in BUDGETS:
            for metric,u in (("utility",utility),("success",success)):
                v=evaluate(q[:,p],a[:,p],u,k)
                values.append(dict(probe=p,budget=k,metric=metric,classes=v["classes"],
                                   privileged=v["privileged"].tolist(),bayes=v["bayes"].tolist(),
                                   gap=v["evidence_deficit"].tolist()))
    arrays.update(params=worlds(split), goals=goals, utility=utility, success=success,
                  supported=supported, table_center=np.asarray(table_centers[0]),
                  table_size=np.asarray(table_sizes[0]))
    result=dict(seed=seed, supported_fraction=float(supported.mean()),
                contact_rollouts=int((arrays["robot"].sum(axis=-1)>0).sum()),
                max_terminal_motion_m=float(np.linalg.norm(xyz-raw[:,:,0,3:6],axis=-1).max()),
                evaluations=values)
    return arrays,result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out; out.mkdir(parents=True,exist_ok=False)
    seeds=list(range(110000,110008))
    split="train"
    manifest=dict(status="exploratory_development_only",protocol="push-calibration-v2",
                  git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  packages={p:md.version(p) for p in ("numpy","gymnasium","gymnasium-robotics","mujoco")},
                  seeds=seeds,plans=PLANS,probes=PROBES,budgets=BUDGETS,
                  horizon=H,offsets=OFFSETS.tolist(),worlds=worlds(split).tolist())
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    records=[]
    for seed in seeds:
        arrays,r=context(seed)
        p=out/f"{seed}.npz"; np.savez_compressed(p,**arrays)
        r["sha256"]=hashlib.sha256(p.read_bytes()).hexdigest()
        records.append(r)
        (out/f"{seed}.json").write_text(json.dumps(r,indent=2,allow_nan=False))
        print(seed, "supported",round(r["supported_fraction"],3),
              "contact rollouts",r["contact_rollouts"],flush=True)
    summary={"contexts":len(records),"worlds":4*len(records),
             "plans":len(PLANS),"goals":len(OFFSETS),
             "supported_fraction":float(np.mean([r["supported_fraction"] for r in records])),
             "metrics":{}}
    for metric in ("utility","success"):
        initial=np.array([next(e["gap"] for e in r["evaluations"] if e["metric"]==metric and e["budget"]==0 and e["probe"]==0) for r in records])
        entry={"mean_initial_gap":float(initial.mean()),
               "mean_initial_gap_by_goal":initial.mean(0).tolist(),
               "contexts_with_gap_gt_1e-6":int((initial.max(1)>1e-6).sum()),
               "context_goal_pairs_with_gap_gt_1e-6":int((initial>1e-6).sum()),
               "max_initial_gap":float(initial.max()),"probe_gain":{}}
        for probe in PROBES:
            entry["probe_gain"][str(probe)]={}
            for budget in BUDGETS:
                def values(r,p):return np.array(next(e["bayes"] for e in r["evaluations"] if e["metric"]==metric and e["budget"]==budget and e["probe"]==p))
                deltas=np.stack([values(r,probe)-values(r,0) for r in records])
                entry["probe_gain"][str(probe)][str(budget)]=dict(
                    mean=float(deltas.mean()),mean_by_goal=deltas.mean(0).tolist())
        summary["metrics"][metric]=entry
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps({k:{j:v for j,v in d.items() if j!="probe_gain" and j!="mean_initial_gap_by_goal"} for k,d in summary["metrics"].items()},indent=2))
if __name__=="__main__":
    main()
