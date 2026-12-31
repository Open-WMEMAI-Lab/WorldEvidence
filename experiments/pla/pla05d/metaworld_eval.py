import os
os.environ["MUJOCO_GL"]="egl"
import metaworld, metaworld.policies as policies, mujoco, numpy as np, json,pickle,warnings, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore",message="Constant")
ROOT=Path(__file__).resolve().parent
TASKS={'push-v3':'SawyerPushV3Policy','pick-place-v3':'SawyerPickPlaceV3Policy','door-open-v3':'SawyerDoorOpenV3Policy'}
def run(task):
 b=metaworld.ML1(task,seed=41)
 # goal visible for author policy; task vectors are exactly official heldout
 d0=[]
 for i in range(16):
  d=pickle.loads(b.test_tasks[i].data)
  d['partially_observable']=False
  for c in ['nominal','shift','pause']:
   for rep in [1,4]:
    env=b.train_classes[task]()
    env.set_task(metaworld.Task(task,pickle.dumps(d)))
    obs,_=env.reset(seed=33000+i)
    state=obs.copy()
    # actual object / door dynamic body: discover names explicitly;
    names=[mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_BODY,j) or '' for j in range(env.model.nbody)]
    if task=='door-open-v3': ids=[j for j,n in enumerate(names) if n in ['door','door_link','doorlink']]
    else: ids=[j for j,n in enumerate(names) if n=='obj']
    if not ids: raise RuntimeError((task,names))
    if c=='shift':
     for j in ids:
      env.model.body_mass[j]*=2
      env.model.body_inertia[j]*=2
      for k in np.where(env.model.geom_bodyid==j)[0]:env.model.geom_friction[k,0]*=.5
     # mj_setConst resets data; restore the entire integration state. No extra observation call.
     spec=mujoco.mjtState.mjSTATE_INTEGRATION
     snapshot=np.empty(mujoco.mj_stateSize(env.model,spec))
     mujoco.mj_getState(env.model,env.data,snapshot,spec)
     mujoco.mj_setConst(env.model,env.data)
     mujoco.mj_setState(env.model,env.data,snapshot,spec)
     mujoco.mj_forward(env.model,env.data)
     restored=np.empty_like(snapshot)
     mujoco.mj_getState(env.model,env.data,restored,spec)
     assert np.max(np.abs(snapshot-restored))<1e-10, np.max(np.abs(snapshot-restored))
    policy=getattr(policies,TASKS[task])()
    rows=[]; act=np.zeros(4)
    for step in range(180):
     pause=c=='pause' and 40<=step<60
     if pause:act=np.array([0,0,0,act[3]])
     elif step%rep==0 or (c=='pause' and step==60):act=policy.get_action(obs)
     old=obs.copy()
     obs,r,terminated,truncated,info=env.step(np.clip(act,-1,1))
     rows.append(np.r_[old,np.clip(act,-1,1),r,float(info['success']),float(info['obj_to_target']),float(terminated),float(truncated)])
     if terminated or truncated:break
    arr=np.stack(rows)
    np.savez_compressed(ROOT/'mw'/f'{task}_{i}_{c}_{rep}.npz', rows=arr, last_obs=obs, original=state, task_vector=d['rand_vec'])
    d0.append(dict(task=task,context=i,condition=c,repeat=rep,n=len(rows),ever=bool(arr[:,44].max()),final=bool(arr[-1,44]),dist=float(arr[-1,45]),body_names=[names[j] for j in ids]))
    env.close()
  print(task,i,flush=True)
 return d0
if __name__=='__main__':
 (ROOT/'mw').mkdir(exist_ok=True)
 with ProcessPoolExecutor(3) as ex: res=sum(ex.map(run,TASKS),[])
 (ROOT/'mw_summary.json').write_text(json.dumps(res,indent=2))
 print('complete',len(res))
