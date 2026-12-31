"""Evaluate prespecified matched-history action ranking in simulation.
Measure executed-alternative regret using models fitted independently of the V14 outcomes."""
import argparse
from pathlib import Path
import numpy as np
from . import sequential_v13 as s

SPLITS = ("id", "joint", "joint_delay")
N = 16
K = 8
START = 4100000
PENALTY = .15
TIE = 1e-8

def contexts():
    for ti, task in enumerate(s.TASKS):
        for si, split in enumerate(SPLITS):
            for seed in range(START + 10000*ti + 1000*si,
                              START + 10000*ti + 1000*si + N):
                yield task, split, seed

def contract(root, out):
    s.contract(root)
    a = s.read(root/"audit.json")
    s.require(a["status"] == "sequential_simulator_trace_audit", "V13 audit required")
    s.require(len(a["records"]) == 480, "Incomplete V13 evaluation")
    c = dict(protocol="matched-history-action-ranking-v14",
             code=s.sha(Path(__file__)), parent=s.sha(root/"contract.json"),
             v13_audit=s.sha(root/"audit.json"),
             models={t:s.sha(root/t/"models/complete.json") for t in s.TASKS},
             splits=list(SPLITS), contexts=N, candidates=K, seed_start=START,
             block=s.BLOCK, support_penalty=PENALTY, tie=TIE,
             primary="joint_delay: greedy minus reactive realized cost, task macro",
             secondary="joint_delay: greedy regret and action-pair concordance",
             note="Fresh simulator seeds; descriptive, fixed V13 ensemble; no real-world counterfactual claim.")
    p = out/"contract.json"
    if p.exists(): s.require(s.read(p)==c, "Changed V14 contract")
    else: s.write(p,c)
    return p

def execute(task, split, seed, candidate, render=False, models=None):
    from .continuous import World, q, integration_state
    from .calibrate import action
    import mujoco
    mass, friction, sigma, lag = s.hidden(seed,split)
    lag=int(lag)
    w=World(task,mass,friction)
    renderer=None
    try:
        ob,_=w.env.reset(seed=seed)
        raw=[np.asarray(ob["observation"],float).copy()]
        center=w.d.geom_xpos[w.table,:2].copy()
        size=w.m.geom_size[w.table,:2].copy()
        goals=s.goals_for(raw[0],center,size,seed)
        noise=s.rng(seed,3).normal(0,sigma,(2*s.BLOCK+1,6))
        obs=[s.measured(raw[0],noise[0])]
        cmd=[]; applied=[]; states=[integration_state(w)]
        times=[float(w.d.time)]; frames=[]
        if render:
            renderer=mujoco.Renderer(w.m,height=160,width=160)
            camera=mujoco.MjvCamera()
            camera.type=mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:]=[*center,.62]
            camera.distance=2.1 if task=="FetchSlide-v4" else 1.5
            camera.azimuth=135; camera.elevation=-35
            marker=mujoco.mj_name2id(w.m,mujoco.mjtObj.mjOBJ_SITE,"target0")
            if marker>=0:w.m.site_rgba[marker,3]=0
        def frame():
            if renderer is not None:
                renderer.update_scene(w.d,camera=camera)
                im=renderer.render().copy()
                s.require(im.shape==(160,160,3) and np.ptp(im)>0,"Invalid RGB")
                frames.append(im)
        def block(p):
            anchor=q(obs[-1][:6])
            for j in range(s.BLOCK):
                c=np.asarray(action(p,j,anchor,q(obs[-1][:6])),float)
                cmd.append(c.copy())
                a=cmd[-lag-1] if len(cmd)>lag else np.zeros(4)
                applied.append(a.copy())
                ob,_,term,trunc,_=w.env.step(a)
                s.require(not term and not trunc,"Unexpected episode end")
                raw.append(np.asarray(ob["observation"],float).copy())
                obs.append(s.measured(raw[-1],noise[len(raw)-1]))
                times.append(float(w.d.time))
                if len(applied)%8==0:frame()
            states.append(integration_state(w))
        frame()
        prefix=s.reactive(obs[-1],goals[0])
        block(prefix)
        first_contact=bool(w.contact()[0])
        first_support=bool(w.support(raw[-1][:6]))
        first=bool(first_support and np.linalg.norm(raw[-1][3:5]-goals[0])<=s.TOL)
        goal=goals[int(first)]
        plans=s.candidates(obs[-1],goal,seed,77100,K)
        block(plans[candidate])
        support=bool(w.support(raw[-1][:6]))
        contact, f=w.contact()
        if contact: np.testing.assert_allclose(f,friction,atol=1e-6,rtol=0)
        d=dict(raw=np.stack(raw), measured=np.stack(obs),
               commands=np.stack(cmd), actions=np.stack(applied),
               states=np.stack(states), time=np.array(times),
               prefix=prefix, plans=plans, goal=goal, goals=goals,
               first=np.array(first), support=np.array(support),
               contacts=np.array([first_contact,contact],dtype=bool),
               params=np.array([mass,friction,sigma,lag]), center=center,size=size)
        s.require(all(np.isfinite(v).all() for v in d.values()),"Nonfinite trace")
        return d, np.array(frames,dtype=np.uint8)
    finally:
        if renderer is not None:renderer.close()
        w.close()

def verify(d, task, split, seed, models):
    from .continuous import q
    from .calibrate import action
    B=s.BLOCK
    raw,obs,cmd,acts=d["raw"],d["measured"],d["commands"],d["actions"]
    s.require(raw.shape==obs.shape==(K,2*B+1,25),"Unexpected observation shape")
    s.require(cmd.shape==acts.shape==(K,2*B,4),"Unexpected action shape")
    s.require(all(np.isfinite(v).all() for v in d.values()),"Nonfinite trace")
    for j in range(K):
        for name in ("raw","measured","commands","actions","states"):
            n=B+1 if name in ("raw","measured") else 2 if name=="states" else B
            np.testing.assert_array_equal(d[name][j,:n],d[name][0,:n])
        for name in ("prefix","plans","goal","goals","first","params","center","size"):
            np.testing.assert_array_equal(d[name][j],d[name][0])
        np.testing.assert_allclose(np.diff(d["time"][j]),.04,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(d["params"][j],s.hidden(seed,split))
        noise=s.rng(seed,3).normal(0,d["params"][j,2],(2*B+1,6))
        np.testing.assert_allclose(obs[j],np.stack([s.measured(x,z) for x,z in zip(raw[j],noise)]),atol=1e-12,rtol=0)
        lag=int(d["params"][j,3])
        np.testing.assert_array_equal(acts[j],np.concatenate((np.zeros((lag,4)),cmd[j]))[:2*B])
        np.testing.assert_array_equal(d["goals"][j],s.goals_for(raw[j,0],d["center"][j],d["size"][j],seed))
        positions=raw[j,[B,2*B],3:5]
        support=d["contacts"][j]&np.all(np.abs(positions-d["center"][j])<=d["size"][j],axis=1)
        np.testing.assert_equal(d["support"][j],support[1])
        np.testing.assert_equal(d["first"][j],support[0] and np.linalg.norm(positions[0]-d["goals"][j,0])<=s.TOL)
        np.testing.assert_array_equal(d["goal"][j],d["goals"][j,int(d["first"][j])])
        np.testing.assert_array_equal(d["plans"][j],s.candidates(obs[j,B],d["goal"][j],seed,77100,K))
        np.testing.assert_array_equal(d["prefix"][j],s.reactive(obs[j,0],d["goals"][j,0]))
        for start,p in ((0,d["prefix"][j]),(B,d["plans"][j,j])):
            anchor=q(obs[j,start,:6])
            for t in range(B):
                np.testing.assert_allclose(cmd[j,start+t],action(p,t,anchor,q(obs[j,start+t,:6])),atol=1e-10,rtol=0)
    goal=d["goal"][0]
    x=obs[0,B]
    plans=d["plans"][0]
    pred, support=s.prediction(models,x,plans)
    forecast_cost=np.linalg.norm(pred[:,3:5]-goal,axis=1)+PENALTY*(1-support)
    final_distance=np.linalg.norm(raw[:,-1,3:5]-goal,axis=1)
    realized_cost=final_distance+PENALTY*(1-d["support"].astype(float))
    ix=int(np.argmin(forecast_cost))
    oracle=int(np.argmin(realized_cost))
    ii,jj=np.triu_indices(K,1)
    actual=realized_cost[ii]-realized_cost[jj]
    estimated=forecast_cost[ii]-forecast_cost[jj]
    valid=np.abs(actual)>TIE
    concord=np.where(np.abs(estimated)<=TIE,.5,(actual*estimated>0).astype(float))
    # Fixed random predictor permutation, preserves score distribution.
    perm=s.rng(seed,77201).permutation(K)
    perm_ix=int(np.argmin(forecast_cost[perm]))
    return dict(task=task,split=split,seed=seed,first_goal_completed=bool(d["first"][0]),
                predicted_cost=forecast_cost.tolist(),realized_cost=realized_cost.tolist(),
                greedy_index=ix,oracle_index=oracle,greedy_cost=float(realized_cost[ix]),
                reactive_cost=float(realized_cost[0]),noop_cost=float(realized_cost[1]),
                random_candidate_mean_cost=float(realized_cost[2:].mean()),
                permuted_score_cost=float(realized_cost[perm_ix]),
                greedy_regret=float(realized_cost[ix]-realized_cost[oracle]),
                reactive_regret=float(realized_cost[0]-realized_cost[oracle]),
                concordant_credit=float(concord[valid].sum()),comparable_pairs=int(valid.sum()),
                greedy_success=bool(d["support"][ix] and final_distance[ix]<=s.TOL),
                oracle_success=bool(np.any(d["support"] & (final_distance<=s.TOL))))

def run(root,out,stage,limit):
    cp=contract(root,out)
    cache={t:s.models_for(root,t)[0] for t in s.TASKS}
    rows=[];done=0
    for task,split,seed in contexts():
        path=out/task/split/f"{seed}.npz"
        receipt=path.with_suffix(".json")
        if stage=="collect" and not receipt.exists():
            if done>=limit:return
            branches=[execute(task,split,seed,j)[0] for j in range(K)]
            d={k:np.stack([x[k] for x in branches]) for k in branches[0]}
            r=verify(d,task,split,seed,cache[task])
            s.save(path,**d)
            s.write(receipt,dict(contract_sha=s.sha(cp),sha256=s.sha(path),metrics=r))
            done+=1
            print("V14 matched context",task,split,seed,flush=True)
        rec=s.read(receipt)
        s.require(rec["contract_sha"]==s.sha(cp) and rec["sha256"]==s.sha(path),"Changed V14 context")
        with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
        r=verify(d,task,split,seed,cache[task])
        s.require(r==rec["metrics"],"Changed V14 metrics")
        rows.append(r)
    s.require(len(rows)==len(s.TASKS)*len(SPLITS)*N,"Incomplete V14")
    if stage=="collect":
        s.write(out/"complete.json",dict(contexts=len(rows),branches=len(rows)*K,contract_sha=s.sha(cp)))
        return
    if stage=="audit":
        groups={}
        for task in s.TASKS:
            groups[task]={}
            for split in SPLITS:
                rr=[r for r in rows if (r["task"],r["split"])==(task,split)]
                delta=np.array([r["greedy_cost"]-r["reactive_cost"] for r in rr])
                b=s.rng(START,881).integers(0,len(delta),(10000,len(delta)))
                q0=sum(r["comparable_pairs"] for r in rr)
                groups[task][split]=dict(contexts=len(rr),greedy_minus_reactive=float(delta.mean()),
                    paired_bootstrap_95=np.quantile(delta[b].mean(1),[.025,.975]).tolist(),
                    mean_greedy_regret=float(np.mean([r["greedy_regret"] for r in rr])),
                    mean_reactive_regret=float(np.mean([r["reactive_regret"] for r in rr])),
                    mean_greedy_minus_permuted=float(np.mean([r["greedy_cost"]-r["permuted_score_cost"] for r in rr])),
                    concordance=sum(r["concordant_credit"] for r in rr)/q0 if q0 else None,
                    comparable_pairs=q0,greedy_success=float(np.mean([r["greedy_success"] for r in rr])),
                    oracle_success=float(np.mean([r["oracle_success"] for r in rr])))
        s.write(out/"audit.json",dict(status="v14_matched_history_trace_audit",contexts=len(rows),branches=len(rows)*K,
            primary=float(np.mean([groups[t]["joint_delay"]["greedy_minus_reactive"] for t in s.TASKS])),
            groups=groups,rows=rows,limits="Candidate-set oracle only. Conditional on fixed state-based model and simulator; trace audit verifies logged commands and outcomes, not independent full-physics replay. Bootstrap descriptive; no hardware or JEPA comparison."))
    else:
        import imageio.v2 as imageio
        s.require(s.read(out/"audit.json")["status"]=="v14_matched_history_trace_audit","Audit required")
        media=out/"media";media.mkdir(exist_ok=True)
        index=[]
        for task in s.TASKS:
            for split in SPLITS:
                for success in (True,False):
                    subset=[r for r in rows if (r["task"],r["split"],r["greedy_success"])==(task,split,success)]
                    if not subset:
                        index.append(dict(task=task,split=split,success=success,status="no_observed_example"));continue
                    r=min(subset,key=lambda x:x["seed"])
                    seed=r["seed"];j=r["greedy_index"]
                    d,frames=execute(task,split,seed,j,True)
                    path=out/task/split/f"{seed}.npz"
                    with np.load(path,allow_pickle=False) as z:
                        for k,v in d.items():np.testing.assert_allclose(v,z[k][j],atol=1e-10,rtol=0)
                    stem=f"{task}-{split}-{seed}-{'success' if success else 'failure'}"
                    with imageio.get_writer(media/(stem+".mp4"),fps=3.125,codec="libx264",macro_block_size=None) as w:
                        for im in frames:w.append_data(im)
                    imageio.imwrite(media/(stem+".png"),frames[-1])
                    index.append(dict(task=task,split=split,seed=seed,success=success,branch=j,trace_sha=s.sha(path),video=stem+".mp4",image=stem+".png"))
        s.write(media/"index.json",index)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("collect","audit","media"),required=True)
    p.add_argument("--limit",type=int,default=4)
    a=p.parse_args()
    s.require(a.limit>0,"Positive limit required")
    run(a.root,a.out,a.stage,a.limit)
