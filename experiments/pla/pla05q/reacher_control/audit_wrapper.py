"""Check Reacher wrapper observation consistency on all 50 released tasks using deterministic privileged PD collision probes. Refreshing the post-step observation holds actions and physical state fixed."""
import json, pathlib, importlib.util, hashlib, sys, csv, os
import numpy as np
from PIL import Image
import gymnasium as gym
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R/'stablewm'))
import stable_worldmodel
# Skip unrelated eager ExpertPolicy import; use untouched native environment submodules.
import types
ns=types.ModuleType("stable_worldmodel.envs.dmcontrol");ns.__path__=[str(R/"stablewm/stable_worldmodel/envs/dmcontrol")];sys.modules[ns.__name__]=ns
spec=importlib.util.spec_from_file_location('author_ood',R/'upstream/preplaywm/ood_wrappers.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def angular(x): return (x+np.pi)%(2*np.pi)-np.pi
def main():
 p=R/'data/reacher_2b_ood_invisible_arc.json'; data=json.loads(p.read_text())
 assert len(data['tasks'])==50 and data['audit_certificate']['multi_body_overlaps']==0
 rows=[]; ex=None
 env=gym.make(data['env_id'],disable_env_checker=True)
 raw=env.unwrapped
 wrapper=mod.OODReacherWrapper(env)
 for idx,task in enumerate(data['tasks']):
  # Source suite only specifies start qpos/qvel and goal qpos; preserve them exactly.
  wrapper.reset(seed=5026,options={'state':np.r_[task['start_qpos'],task['start_qvel']]})
  wrapper.configure_ood(arc_theta=task['stop_center'],arc_half_ang=task['stop_half'],arc_r_min=task['barrier_r_min'],damping_mult=task['damping_mult'])
  phy=raw.env.physics
  assert np.array_equal(phy.data.qpos,np.array(task['start_qpos'])) and np.array_equal(phy.data.qvel,np.array(task['start_qvel']))
  goal=np.asarray(task['goal_qpos'])
  # A fixed, declared privileged probe induces approaches to the released obstacle.
  for t in range(60):
   q0=phy.data.qpos.copy();v0=phy.data.qvel.copy()
   a=np.clip(4.0*angular(goal-q0)-0.5*v0,-1.,1.).astype(np.float64)
   before_hits=wrapper.ood_hits
   obs,rew,term,trunc,info=wrapper.step(a)
   hit=wrapper.ood_hits-before_hits
   q=phy.data.qpos.copy();v=phy.data.qvel.copy()
   obs_fresh=raw._obs_to_array(raw.env.task.get_observation(phy));info_fresh=raw.info
   qerr=float(np.linalg.norm(info['qpos']-q));verr=float(np.linalg.norm(info['qvel']-v));oerr=float(np.linalg.norm(obs-obs_fresh))
   row=dict(task=idx,step=t,hit=hit,qpos_error_rad=qerr,qvel_error=verr,obs_error=oerr,corrected_obs_error=float(np.linalg.norm(obs_fresh-raw._obs_to_array(raw.env.task.get_observation(phy)))),corrected_info_qpos_error=float(np.linalg.norm(info_fresh['qpos']-phy.data.qpos)),stale_goal_error=float(np.linalg.norm(angular(info['qpos']-goal))),actual_goal_error=float(np.linalg.norm(angular(q-goal))),actual_qpos=q.tolist(),actual_qvel=v.tolist(),returned_qpos=info['qpos'].tolist(),returned_qvel=info['qvel'].tolist(),command=a.tolist())
   rows.append(row)
   if hit and ex is None:
    # Live render after rollback, and render exactly the state reported in stale info.
    # Restore exact post-step physics state after this read-only diagnostic render.
    after=raw.render().copy(); full=phy.get_state().copy()
    phy.data.qpos[:]=info['qpos']; phy.data.qvel[:]=info['qvel'];phy.forward()
    stale=raw.render().copy()
    phy.set_state(full);phy.forward()
    after2=raw.render().copy()
    assert np.array_equal(after,after2)
    ex={'task':idx,'step':t,'pixel_MAE':float(np.mean(np.abs(stale.astype(float)-after.astype(float)))),'pixel_fraction_changed':float(np.mean(np.any(stale!=after,axis=-1))),'returned_qpos':info['qpos'].tolist(),'actual_qpos':q.tolist(),'note':'The returned numerical observation precedes rollback. Rendering after rollback reflects the current state; the stale-state image is a diagnostic rendering of the returned coordinates.'}
    np.savez_compressed(R/'example_frames.npz',reported_state=stale,actual_postrollback=after)
    Image.fromarray(stale).save(R/'example_stale_pose.png');Image.fromarray(after).save(R/'example_actual_pose.png')
  print('task',idx,'hits',wrapper.ood_hits,flush=True)
 env.close()
 for k in ('hit','qpos_error_rad','qvel_error','obs_error'): assert all(np.isfinite(r[k]) for r in rows)
 hits=[r for r in rows if r['hit']]; nohits=[r for r in rows if not r['hit']]
 summary={'suite':'reacher_2b_ood_invisible_arc','suite_sha256':sha(p),'source_suite_revision':'cd14112f9adcca4af9fe2e5caf6893c565f4214d','preplay_commit':'9ed4ab2ad5a4ee11cbf6ea4ae3beda4a3e47ca48','stablewm_commit':(R/'stablewm.commit').read_text().strip(),'tasks':50,'steps_per_task':60,'n_steps':len(rows),'hits':len(hits),'tasks_with_hits':len(set(r['task'] for r in hits)),'probe':'privileged deterministic PD torque to source goal; same physical action stream, not a learned planner','hit_obs_mismatch_count_gt_1e-6':int(sum(r['obs_error']>1e-6 for r in hits)),'hit_qpos_mismatch_count_gt_1e-6':int(sum(r['qpos_error_rad']>1e-6 for r in hits)),'hit_mean_qpos_error_rad':float(np.mean([r['qpos_error_rad'] for r in hits])),'hit_max_qpos_error_rad':float(np.max([r['qpos_error_rad'] for r in hits])),'hit_mean_observation_error_L2':float(np.mean([r['obs_error'] for r in hits])),'nohit_obs_mismatch_count_gt_1e-6':int(sum(r['obs_error']>1e-6 for r in nohits)),'corrected_qpos_error_max':max(r['corrected_info_qpos_error'] for r in rows),'corrected_obs_error_max':max(r['corrected_obs_error'] for r in rows),'example':ex}
 (R/'audit_results.json').write_text(json.dumps(summary,indent=2));(R/'audit_rows.json').write_text(json.dumps(rows));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
