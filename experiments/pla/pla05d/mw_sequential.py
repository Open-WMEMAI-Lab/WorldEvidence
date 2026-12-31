import metaworld, metaworld.policies as policies, mujoco, numpy as np,pickle,json,warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings('ignore',message='Constant')
P=Path(__file__).resolve().parent
TASKS={'push-v3':'SawyerPushV3Policy','pick-place-v3':'SawyerPickPlaceV3Policy'}
def run(task):
 b=metaworld.ML1(task,seed=72);results=[]
 for i in range(12):
  # Get actual target positions from official goal reset, independent of execution state.
  goals=[]
  for j in [i,i+12,i+24]:
   e=b.train_classes[task]();d=pickle.loads(b.test_tasks[j].data);d['partially_observable']=False
   e.set_task(metaworld.Task(task,pickle.dumps(d)));e.reset(seed=55000+j);goals.append(e._target_pos.copy());e.close()
  for rep in (1,4):
   e=b.train_classes[task]();d=pickle.loads(b.test_tasks[i].data);d['partially_observable']=False
   e.set_task(metaworld.Task(task,pickle.dumps(d)));obs,_=e.reset(seed=55000+i)
   p=getattr(policies,TASKS[task])();act=np.zeros(4);rows=[];metrics=[];pause_drift=None;total=0
   for stage,goal in enumerate(goals):
    e._target_pos=goal.copy()
    # policy goal visibility follows standard full observation last 3 fields
    obs=e._get_obs()
    assert np.allclose(obs[-3:],goal)
    stages=[]
    for t in range(120):
     if t%rep==0: act=p.get_action(obs)
     old=obs.copy();obs,r,term,trunc,info=e.step(np.clip(act,-1,1))
     force=np.zeros(6);peak=0.
     for j in range(e.data.ncon):
      mujoco.mj_contactForce(e.model,e.data,j,force);peak=max(peak,float(np.linalg.norm(force[:3])))
     rows.append(np.r_[stage,t,old,np.clip(act,-1,1),r,info['success'],peak]);stages.append(float(info['success']));total+=1
     if term or trunc:raise RuntimeError(f'Unexpected episode termination {task} {i} {stage} {t}')
    metrics.append({'ever':bool(max(stages)),'final':bool(stages[-1]),'final_distance':float(info['obj_to_target'])})
    if stage==0:
     q=obs[4:7].copy();drift=[]
     for t in range(20):
      old=obs.copy();hold=np.array([0,0,0,np.clip(act[3],-1,1)])
      obs,r,term,trunc,info=e.step(hold);drift.append(np.linalg.norm(obs[4:7]-q))
      force=np.zeros(6);peak=0.
      for j in range(e.data.ncon):
       mujoco.mj_contactForce(e.model,e.data,j,force);peak=max(peak,float(np.linalg.norm(force[:3])))
      rows.append(np.r_[-1,t,old,hold,r,info['success'],peak]);total+=1
      if term or trunc:raise RuntimeError('pause termination')
     pause_drift=float(max(drift))
   z=np.stack(rows);np.savez_compressed(P/'mw_sequential'/f'{task}_{i}_{rep}.npz',trace=z,goals=np.stack(goals),last_obs=obs)
   results.append(dict(task=task,context=i,repeat=rep,stages=metrics,all_final=all(s['final'] for s in metrics),all_ever=all(s['ever'] for s in metrics),pause_max_obj_drift_m=pause_drift,sampled_peak_contact_N=float(z[:,-1].max()),steps=total));e.close()
  print(task,i,flush=True)
 return results
if __name__=='__main__':
 (P/'mw_sequential').mkdir(exist_ok=True)
 with ProcessPoolExecutor(2) as p:res=sum(p.map(run,TASKS),[])
 (P/'mw_sequential_summary.json').write_text(json.dumps(res,indent=2)); print('complete',len(res))
