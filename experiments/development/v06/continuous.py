"""Collect V6 online two-macro executions with continuously sampled hidden dynamics."""
import argparse,concurrent.futures as cf,hashlib,json,os
from pathlib import Path
import numpy as np
import gymnasium as gym
import gymnasium_robotics
import mujoco
from .calibrate import action
from .benchmark import save,write,sha
from .resume import git,valid
from .confirm import PACKAGES
from .continuous_model import SEEDS,plan,goal_plan,feature,fit,choose
from .empirical import ci
import importlib.metadata as md

gym.register_envs(gymnasium_robotics)
TASKS=("FetchPush-v4","FetchSlide-v4")
H=112; BLOCK=56
# Disjoint seeds per task and split. Uniform continuous draws, not four known worlds.
DESIGN={"train":(1100000,512),"validation":(1200000,128),"id":(1300000,32),
        "mass":(1400000,32),"friction":(1500000,32),"joint":(1600000,32),"noisy_joint":(1700000,32)}
METHODS=("random","reactive","current","history")
RANGES={"train":((.75,1.5),(.35,.85),(0.,.004)),
        "validation":((.75,1.5),(.35,.85),(0.,.004)),
        "id":((.75,1.5),(.35,.85),(0.,.004)),
        "mass":((2.25,3.25),(.35,.85),(0.,.004)),
        "friction":((.75,1.5),(.10,.22),(0.,.004)),
        "joint":((2.25,3.25),(.10,.22),(0.,.004)),
        "noisy_joint":((2.25,3.25),(.10,.22),(.008,.016))}
SAMPLE_STEPS=np.arange(0,57,8)
FRAME_STEPS=np.arange(0,H+1,8)
STATE=mujoco.mjtState.mjSTATE_INTEGRATION
MODEL_CACHE={}
def integration_state(w):
    x=np.empty(mujoco.mj_stateSize(w.m,STATE));mujoco.mj_getState(w.m,w.d,x,STATE);return x
def seeds(task,split):
    start,n=DESIGN[split]
    return range(start+10000*TASKS.index(task),start+10000*TASKS.index(task)+n)
def hidden(seed,split):
    rng=np.random.default_rng(np.random.SeedSequence([20261126,seed,1]))
    return np.array([rng.uniform(*r) for r in RANGES[split]])
def obs6(obs):return np.asarray(obs["observation"][:6],dtype=float).copy()
def q(x):return np.rint(x/.002).astype(np.int32)
class World:
    def __init__(self,task,mass,friction):
        self.env=gym.make(task,max_episode_steps=128)
        self.base=self.env.unwrapped;self.m=self.base.model;self.d=self.base.data
        m=self.m
        body=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"object0")
        self.obj=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,"object0")
        table=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"table0")
        if min(body,self.obj,table)<0:raise RuntimeError("Unexpected official asset")
        geoms=np.flatnonzero(m.geom_bodyid==table)
        if len(geoms)!=1:raise RuntimeError("Unexpected table geometry")
        self.table=int(geoms[0]);m.body_inertia[body]*=mass/m.body_mass[body];m.body_mass[body]=mass
        m.geom_friction[[self.obj,self.table],0]=friction
        mujoco.mj_setConst(m,self.d)
        self.parameters=np.array([m.body_mass[body],m.geom_friction[self.obj,0]])
        np.testing.assert_allclose(self.parameters,[mass,friction],atol=1e-12,rtol=0)
    def contact(self):
        contacts=[c for c in self.d.contact[:self.d.ncon] if {int(c.geom1),int(c.geom2)}=={self.obj,self.table}]
        f=np.mean([c.friction[0] for c in contacts]) if contacts else np.nan
        return bool(contacts),float(f)
    def support(self,x):
        return self.contact()[0] and bool(np.all(abs(x[3:5]-self.d.geom_xpos[self.table,:2])<=self.m.geom_size[self.table,:2]))
    def close(self):self.env.close()
def rollout(task,split,seed,method,models=None):
    mass,friction,sigma=hidden(seed,split)
    w=World(task,mass,friction)
    try:
        obs,_=w.env.reset(seed=seed);raw=[obs6(obs)]
        # The exact same noise stream is paired across methods. Only noisy positions enter controller/model.
        nr=np.random.default_rng(np.random.SeedSequence([20261126,seed,2]))
        noise=nr.normal(0,sigma,(H+1,6))
        measured=[raw[0]+noise[0]]
        gr=np.random.default_rng(np.random.SeedSequence([20261126,seed,3]))
        angle=gr.uniform(-np.pi,np.pi);r=gr.uniform(.04,.14)
        goal=raw[0][3:5]+r*np.array([np.cos(angle),np.sin(angle)])
        center=w.d.geom_xpos[w.table,:2].copy();size=w.m.geom_size[w.table,:2].copy()
        goal=np.clip(goal,center-size+.04,center+size-.04)
        rng=np.random.default_rng(np.random.SeedSequence([20261126,seed,4]))
        actions=[];plans=[];supports=[];frictions=[];times=[float(w.d.time)];states=[integration_state(w)]
        for stage in range(2):
            x=measured[-1];history=np.asarray(measured)[SAMPLE_STEPS] if stage else np.zeros((8,6))
            prev=plans[-1] if stage else np.zeros(4)
            if method=="random":
                p=np.zeros(4) if rng.random()<.10 else plan(rng)[0]
            elif method=="reactive":p=goal_plan(x,goal)
            else:
                p=choose(models,x,history,prev,goal,stage,method=="history",rng)
            plans.append(p.copy());anchor=q(x)
            for t in range(BLOCK):
                a=action(p,t,anchor,q(measured[-1]))
                obs,_,term,trunc,_=w.env.step(a)
                if term or trunc:raise RuntimeError("Unexpected termination")
                xtrue=obs6(obs);raw.append(xtrue);measured.append(xtrue+noise[len(raw)-1]);actions.append(a.copy())
                times.append(float(w.d.time));frictions.append(w.contact()[1])
                if len(actions)%8==0:states.append(integration_state(w))
            supports.append(w.support(raw[-1]))
        raw=np.asarray(raw);measured=np.asarray(measured);actions=np.asarray(actions);times=np.asarray(times)
        np.testing.assert_allclose(np.diff(times),w.base.dt,atol=1e-9,rtol=0)
        f=np.asarray(frictions);np.testing.assert_allclose(f[np.isfinite(f)],friction,atol=1e-6)
        assert np.isfinite(raw).all() and np.isfinite(measured).all() and abs(actions).max()<=1
        dist=float(np.linalg.norm(raw[-1,3:5]-goal))
        return dict(raw=raw,measured=measured,actions=actions,plans=np.asarray(plans),support=np.asarray(supports),
                    time=times,states=np.stack(states),friction=f,params=np.array([mass,friction,sigma]),goal=goal,table_center=center,table_size=size,
                    utility=np.array(max(0,1-dist/.2)*supports[-1]),success=np.array((dist<=.03) and supports[-1]))
    finally:w.close()
def contract():
    if git("status","--porcelain","--untracked-files=no"):raise RuntimeError("Tracked code changed")
    actual={p:md.version(p) for p in PACKAGES}
    if actual!=PACKAGES:raise RuntimeError(f"Physics versions differ: {actual}")
    return json.loads(json.dumps(dict(protocol="continuous-fetch-v6",git=git("rev-parse","HEAD"),packages=actual,tasks=TASKS,
                    design=DESIGN,ranges=RANGES,methods=METHODS,horizon=H,block=BLOCK,model_seeds=SEEDS,frame_steps=FRAME_STEPS.tolist(),
                    note="Continuous random parameters and plans; no finite-world oracle.")))
def path(root,task,split,seed,method):
    return root/task/split/f"{seed}-{method}.npz"
def init_worker(models):
    global MODEL_CACHE
    MODEL_CACHE=models
def job(args):
    root,task,split,seed,method=args;models=MODEL_CACHE.get(task);p=path(root,task,split,seed,method)
    if valid(p):return
    d=rollout(task,split,seed,method,models);p.parent.mkdir(parents=True,exist_ok=True)
    save(p,**d);write(p.with_suffix(".json"),dict(sha256=sha(p),seed=seed,method=method))
def read(p):
    if not valid(p):raise RuntimeError(f"Missing actual episode: {p}")
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def batch(root,task,split):
    x=[];y=[]
    for seed in seeds(task,split):
        d=read(path(root,task,split,seed,"random"));m=d["measured"]
        for stage in range(2):
            start=stage*BLOCK;end=start+BLOCK
            h=m[SAMPLE_STEPS] if stage else np.zeros((8,6));prev=d["plans"][0] if stage else np.zeros(4)
            target=np.r_[(d["raw"][end,3:6]-m[start,3:6])/.2,float(d["support"][stage])]
            for history in (False,True):
                x.append(feature(m[start],h,prev,d["plans"][stage],stage,history)[0]);y.append(target)
    return np.stack(x),np.stack(y)
def fit_all(root):
    for task in TASKS:
        dest=root/task/"models";dest.mkdir(exist_ok=True)
        if (dest/"complete.json").exists():
            models_for(root,task);print("Frozen models already verified:",task,flush=True);continue
        if any((root/task/s).exists() for s in list(DESIGN)[2:]):raise RuntimeError("Refuse refitting after test execution")
        tr,y=batch(root,task,"train");va,vy=batch(root,task,"validation")
        for seed in SEEDS:
            model=fit(tr,y,va,vy,seed);p=dest/f"{seed}.npz";save(p,**model)
            print(task,seed,"validation loss",model["validation_loss"],"ridge",model["reg"],flush=True)
        # Freeze exact training/validation data and fitted model hashes before test execution.
        write(dest/"complete.json",dict(inputs={str(path(root,task,s,i,"random").relative_to(root)):sha(path(root,task,s,i,"random")) for s in ("train","validation") for i in seeds(task,s)},models={str(i):sha(dest/f"{i}.npz") for i in SEEDS}))
def models_for(root,task):
    dest=root/task/"models";r=json.loads((dest/"complete.json").read_text())
    if any(sha(root/p)!=h for p,h in r["inputs"].items()):raise RuntimeError("Training data changed")
    models=[]
    for seed in SEEDS:
        p=dest/f"{seed}.npz"
        if sha(p)!=r["models"][str(seed)]:raise RuntimeError("Model hash changed")
        with np.load(p,allow_pickle=False) as d:models.append({k:d[k] for k in d.files})
    return models
def summarize(root):
    report={}
    for task in TASKS:
        report[task]={}
        for split in list(DESIGN)[2:]:
            records={m:[] for m in METHODS}
            for seed in seeds(task,split):
                d={m:read(path(root,task,split,seed,m)) for m in METHODS}
                for m,x in d.items():
                    np.testing.assert_array_equal(x["params"],d["random"]["params"]);np.testing.assert_array_equal(x["goal"],d["random"]["goal"]);np.testing.assert_array_equal(x["raw"][0],d["random"]["raw"][0])
                    np.testing.assert_allclose(x["measured"]-x["raw"],d["random"]["measured"]-d["random"]["raw"],atol=1e-12,rtol=0)
                    assert x["raw"].shape==x["measured"].shape==(H+1,6) and x["actions"].shape==(H,4) and x["states"].shape[0]==len(FRAME_STEPS)
                    assert np.isfinite(x["states"]).all() and np.isfinite(x["raw"]).all() and np.isfinite(x["measured"]).all()
                    np.testing.assert_allclose(np.diff(x["time"]),.04,atol=1e-9,rtol=0)
                    np.testing.assert_array_equal(x["support"],[np.isfinite(x["friction"][j-1]) and np.all(abs(x["raw"][j,3:5]-x["table_center"])<=x["table_size"]) for j in (BLOCK,H)])
                    dist=np.linalg.norm(x["raw"][-1,3:5]-x["goal"]);u=max(0,1-dist/.2)*x["support"][-1]
                    np.testing.assert_allclose(x["utility"],u,atol=1e-12,rtol=0);assert bool(x["success"])==bool((dist<=.03) and x["support"][-1])
                    records[m].append([float(x["utility"]),float(x["success"]),float(x["support"][-1])])
                # Same frozen model and same first decision; only history availability changes at step 56.
                for k,n in (("plans",1),("raw",57),("measured",57),("actions",56)):
                    np.testing.assert_array_equal(d["current"][k][:n],d["history"][k][:n])
            x={m:np.asarray(v) for m,v in records.items()}
            r={m:{k:ci(v[:,i]) for i,k in enumerate(("utility","success","support"))} for m,v in x.items()}
            for m in ("current","reactive","random"):
                r["history_minus_"+m]={k:ci((x["history"]-x[m])[:,i]) for i,k in enumerate(("utility","success","support"))}
            report[task][split]=r;print(task,split,json.dumps(r),flush=True)
    write(root/"summary.json",report);write(root/"complete.json",dict(status="continuous_actual_online_evaluation_complete",manifest_sha=sha(root/"manifest.json"),train_validation_episodes=1280,test_episodes=1280))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);ap.add_argument("--stage",choices=("collect","fit","evaluate","summary"),required=True);ap.add_argument("--workers",type=int,default=4);ap.add_argument("--limit",type=int,default=100000)
    a=ap.parse_args();root=a.out.resolve();root.mkdir(parents=True,exist_ok=True)
    m=contract();mp=root/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=m:raise RuntimeError("Different V6 contract")
    if not mp.exists():write(mp,m)
    if a.stage=="fit":fit_all(root);return
    if a.stage=="summary":summarize(root);return
    if a.workers<1 or a.limit<0:ap.error("Invalid worker count or limit")
    todo=[]
    models={task:models_for(root,task) for task in TASKS} if a.stage=="evaluate" else {}
    for task in TASKS:
        for split in (("train","validation") if a.stage=="collect" else list(DESIGN)[2:]):
            for seed in seeds(task,split):
                for method in (("random",) if a.stage=="collect" else METHODS):
                    if not valid(path(root,task,split,seed,method)):todo.append((root,task,split,seed,method))
    todo=todo[:a.limit]
    with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker,initargs=(models,)) as pool:
        for n,_ in enumerate(pool.map(job,todo,chunksize=1),1):
            if n%16==0 or n==len(todo):print(a.stage,n,"/",len(todo),flush=True)
if __name__=="__main__":main()
