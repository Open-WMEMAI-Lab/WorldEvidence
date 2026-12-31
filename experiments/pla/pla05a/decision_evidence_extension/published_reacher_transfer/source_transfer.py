import os
os.environ.setdefault('MUJOCO_GL','egl')
import json, hashlib, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from dm_control import suite
import mujoco
from mujoco import rollout
import run as base
HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source_damping.json'
b=SOURCE.read_bytes(); assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()=='c241685b08c020fbf01712d71f08cd1dadfa233e'
DATA=json.loads(b); assert len(DATA['tasks'])==50
BASEMAKE=base.make
goal=None
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
def make(idx,cond):
    env,ts=BASEMAKE(5026,'nominal')
    task=DATA['tasks'][idx]
    assert task['damping_mult']==2. and task['stop_center'] is None
    env.physics.model.dof_damping[:]*=task['damping_mult']
    mujoco.mj_setConst(env.physics.model.ptr,env.physics.data.ptr)
    with env.physics.reset_context():
        env.physics.data.qpos[:]=task['start_qpos']
        env.physics.data.qvel[:]=task['start_qvel']
        env.physics.named.model.geom_pos['target',:2]=base.finger(np.array(task['goal_qpos']))
    ts=ts._replace(observation=env.task.get_observation(env.physics))
    np.testing.assert_array_equal(env.physics.data.qpos,task['start_qpos'])
    np.testing.assert_array_equal(env.physics.data.qvel,task['start_qvel'])
    return env,ts
def predict(obs,model,data):
    start=np.tile(np.r_[0.,obs[:4]],(len(base.MENU),1))
    states,_=rollout.rollout(model,data,start,base.MENU)
    err=np.linalg.norm(wrap(states[:,:,1:3]-goal),axis=-1)
    return np.stack((err[:,3],err[:,-1],.5*(err[:,3]+err[:,-1])),axis=-1)
def work(idx):
    global goal
    goal=np.asarray(DATA['tasks'][idx]['goal_qpos'])
    nominal,_=BASEMAKE(912,'nominal')
    model=nominal.physics.model.ptr; data=mujoco.MjData(model)
    base.make=make; base.predict=predict
    rows=[];out=HERE/'source_cases';out.mkdir(exist_ok=True)
    for arm in base.ARMS:
        path=out/f'{idx:02d}_{arm}.npz'
        if path.exists():
            with np.load(path) as f: arr=dict(f)
        else:
            arr=base.episode(idx,'source_damping',arm,model,data); np.savez_compressed(path,**arr)
        base.verify(idx,'source_damping',arr,model,data,arm)
        err=np.linalg.norm(wrap(arr['obs'][:,:2]-goal),axis=1)
        rows.append(dict(case=idx,arm=arm,file=path.name,sha256=base.sha(path),terminal_joint=float(err[-1]<=.15),sustained_joint=float(np.all(err[-8:]<=.15)),terminal_rad=float(err[-1]),prehold_rad=float(err[92]),maxhold_rad=float(err[-8:].max()),drift_rad=float(np.linalg.norm(wrap(arr['obs'][-1,:2]-arr['obs'][92,:2]))),**base.metrics(arr)))
    print('source',idx,'exact checked',flush=True)
    return rows
def main():
    start=time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for job in pool.map(work,range(50)) for r in job]
    group={a:[r for r in rows if r['arm']==a] for a in base.ARMS}
    keys=list(rows[0].keys())[4:]
    results={a:{k:float(np.mean([r[k] for r in group[a]])) for k in keys} for a in base.ARMS}
    results['paired']={f'{a}-{b}':{k:base.ci(np.array([r[k] for r in group[a]])-np.array([r[k] for r in group[b]])) for k in keys} for a,b in [('joint','endpoint'),('hold_only','endpoint'),('joint','hold_only')]}
    d=dict(source_sha256=base.sha(SOURCE),protocol_sha256=base.sha(HERE/'source_protocol.json'),base_code_sha256=base.sha(HERE/'run.py'),code_sha256=base.sha(__file__),wall_seconds=time.time()-start,source_cases=50,episodes=len(rows),native_controls=len(rows)*100,independent_replay_controls=len(rows)*100,candidate_prediction_steps=len(rows)*45*169*12,exact_replay_and_candidate_scores=True,results=results,rows=rows)
    (HERE/'source_cases'/'receipt.json').write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
