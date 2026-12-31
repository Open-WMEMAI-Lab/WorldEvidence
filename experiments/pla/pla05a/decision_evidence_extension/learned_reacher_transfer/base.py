import os
os.environ.setdefault("MUJOCO_GL","egl")
import json, hashlib, itertools, time, argparse, importlib.metadata as im
from pathlib import Path
import numpy as np
from dm_control import suite
import mujoco
from mujoco import rollout
from scipy.stats import t as student
HERE=Path(__file__).resolve().parent
CONDITIONS=('nominal','damping_ood','compound_ood')
ARMS=('endpoint','hold_only','joint')
ACT=np.array(list(itertools.product((-1.,0.,1.),repeat=2))+[(-.5,0),(.5,0),(0,-.5),(0,.5)])
PAIRS=np.array(list(itertools.product(range(len(ACT)),repeat=2)))
MENU=np.zeros((len(PAIRS),12,2))
MENU[:,:2]=ACT[PAIRS[:,0],None,:]
MENU[:,2:4]=ACT[PAIRS[:,1],None,:]
SEED_DEV=list(range(4100,4104)); SEED_TEST=list(range(41100,41132))
PROT=HERE/'protocol.json'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def make(seed,cond):
    env=suite.load('reacher','hard',task_kwargs={'random':seed})
    if cond!='nominal':
        env.physics.model.dof_damping[:]*=2 if cond=='damping_ood' else 2.5
        if cond=='compound_ood':
            env.physics.model.body_mass[1:]*=1.6
            env.physics.model.body_inertia[1:]*=1.6
        # update derived constants after mass/inertia change
        mujoco.mj_setConst(env.physics.model.ptr,env.physics.data.ptr)
    obs=env.reset()
    return env,obs
def finger(q):
    return .12*np.stack((np.cos(q[...,0])+np.cos(q[...,0]+q[...,1]), np.sin(q[...,0])+np.sin(q[...,0]+q[...,1])),axis=-1)
def vec(ts):return np.concatenate((ts.observation['position'],ts.observation['velocity'],ts.observation['to_target']))
def integration(e):
    m,d=e.physics.model.ptr,e.physics.data.ptr
    state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    return state
def predict(obs,model,data):
    # q and v are native task observation. Model independent of the evaluation environment.
    goal=finger(obs[:2])+obs[4:]
    start=np.tile(np.r_[0.,obs[:4]],(len(MENU),1))
    states,_=rollout.rollout(model,data,start,MENU)
    err=np.linalg.norm(finger(states[:,:,1:3])-goal,axis=-1)
    return np.stack((err[:,3],err[:,-1],.5*(err[:,3]+err[:,-1])),axis=-1)
def episode(seed,cond,arm,model,data):
    e,ts=make(seed,cond)
    observations=[vec(ts)]; integrations=[integration(e)]; rewards=[np.nan]; acts=[]
    choices=[]; scores=[]; count=0
    q=ts.observation['position']; actual=e.physics.named.data.geom_xpos['finger',:2]
    assert np.max(np.abs(finger(q)-actual))<1e-10
    def step(a):
        nonlocal ts
        ts=e.step(a)
        observations.append(vec(ts));integrations.append(integration(e));rewards.append(ts.reward);acts.append(a.copy())
        assert not ts.last()
    while len(acts)<92:
        vals=predict(vec(ts),model,data)
        j=1 if len(acts)==88 else ARMS.index(arm)
        idx=int(np.argmin(vals[:,j])); scores.append(vals);choices.append(idx); count+=len(MENU)*MENU.shape[1]
        for a in MENU[idx,:4 if len(acts)==88 else 2]:step(a)
    for _ in range(8):step(np.zeros(2))
    assert len(acts)==100 and len(scores)==45 and count==45*169*12
    return dict(obs=np.array(observations),integration=np.array(integrations),reward=np.array(rewards),actions=np.array(acts),choices=np.array(choices),scores=np.array(scores),query_count=count)
def verify(seed,cond,arr,model,data,arm):
    e,ts=make(seed,cond); np.testing.assert_array_equal(vec(ts),arr['obs'][0]); np.testing.assert_array_equal(integration(e),arr['integration'][0])
    for i,a in enumerate(arr['actions']):
        ts=e.step(a)
        np.testing.assert_array_equal(vec(ts),arr['obs'][i+1]);np.testing.assert_array_equal(integration(e),arr['integration'][i+1]); assert ts.reward==arr['reward'][i+1]
    for k,idx in enumerate(arr['choices']):
        i=k*2; vals=predict(arr['obs'][i],model,data); np.testing.assert_array_equal(vals,arr['scores'][k]); j=1 if i==88 else ARMS.index(arm)
        assert idx==np.argmin(vals[:,j]); np.testing.assert_array_equal(arr['actions'][i:i+(4 if i==88 else 2)],MENU[idx,:(4 if i==88 else 2)])
    np.testing.assert_array_equal(arr['actions'][-8:],np.zeros((8,2)))
def metrics(a):
    dist=np.linalg.norm(a['obs'][:,4:],axis=1)
    return dict(terminal=float(a['reward'][-1]==1),sustained=float(np.all(a['reward'][-8:]==1)),prehold=float(a['reward'][92]==1),ever=float(np.any(a['reward'][1:]==1)),terminal_mm=float(dist[-1]*1000),prehold_mm=float(dist[92]*1000),maxhold_mm=float(dist[-8:].max()*1000),drift_mm=float(np.linalg.norm(a['obs'][-1,4:]-a['obs'][92,4:])*1000),query_count=int(a['query_count']))
def ci(v):
    v=np.asarray(v); m=v.mean(); d=student.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)); return [float(m),float(m-d),float(m+d)]
def work(args):
    split,s=args
    out=HERE/split;out.mkdir(exist_ok=True)
    model_env,_=make(912,'nominal'); model=model_env.physics.model.ptr; data=mujoco.MjData(model)
    rows=[]
    for cond in CONDITIONS:
        for arm in ARMS:
            path=out/f'{s}_{cond}_{arm}.npz'
            if path.exists():
                with np.load(path) as f: arr=dict(f)
            else:
                arr=episode(s,cond,arm,model,data);np.savez_compressed(path,**arr)
            verify(s,cond,arr,model,data,arm)
            rows.append(dict(seed=s,condition=cond,arm=arm,file=path.name,sha256=sha(path),**metrics(arr)))
    print(split,s,'verified',len(rows),flush=True)
    return rows
def main(split,workers=1):
    start=time.time(); seeds=SEED_DEV if split=='dev' else SEED_TEST
    out=HERE/split;out.mkdir(exist_ok=True)
    if workers==1:
        rows=[r for seed in seeds for r in work((split,seed))]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows=[r for job in pool.map(work,[(split,seed) for seed in seeds]) for r in job]
    arr=np.load(out/rows[0]['file'])
    results={}
    keys=list(metrics(arr))
    for cond in CONDITIONS:
        group={a:[r for r in rows if r['condition']==cond and r['arm']==a] for a in ARMS}
        results[cond]={a:{k:float(np.mean([r[k] for r in group[a]])) for k in keys} for a in ARMS}
        results[cond]['paired']={f'{a}-{b}':{k:ci(np.array([r[k] for r in group[a]])-np.array([r[k] for r in group[b]])) for k in keys} for a,b in [('joint','endpoint'),('hold_only','endpoint'),('joint','hold_only')]}
    receipt=dict(protocol_sha256=sha(PROT),code_sha256=sha(__file__),versions={k:im.version(k) for k in ['dm_control','mujoco','numpy','scipy']},split=split,contexts=len(seeds),episodes=len(rows),native_controls=len(rows)*100,independent_replay_controls=len(rows)*100,candidate_prediction_steps=len(rows)*45*169*12,all_replay_and_candidate_scores_exact=True,wall_seconds=time.time()-start,results=results,rows=rows)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({k:v for k,v in receipt.items() if k!='rows'},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['dev','test']);p.add_argument('--workers',type=int,default=1);a=p.parse_args();main(a.split,a.workers)

