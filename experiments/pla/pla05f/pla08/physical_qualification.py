"""Separate exact-action control for actuator-only, friction-only and image-only changes."""
import json
from pathlib import Path
import numpy as np
import gymnasium as gym,gym_pusht
from verify_analyze import R,P
def run(seed,actions,kind):
 e=gym.make('gym_pusht/PushT-v0',obs_type='state',render_mode='rgb_array')
 obs,info=e.reset(seed=seed);base=e.unwrapped.k_p
 baseline=[float(s.friction) for b in (e.unwrapped.agent,e.unwrapped.block) for s in b.shapes]
 trace=[]
 for t,cmd in enumerate(actions):
  if kind in ('gain','both','both_contrast'):
   e.unwrapped.k_p=base*(1 if t<25 else .65 if t<95 else .35 if t<155 else .85)
  if kind in ('friction','both','both_contrast') and t>=95:
   for b in (e.unwrapped.agent,e.unwrapped.block):
    for s in b.shapes:s.friction=.7
  obs,_,_,_,i=e.step(cmd);trace.append(np.r_[i['pos_agent'],i['block_pose'],i['coverage']])
  if kind=='both_contrast' and t in P['decision_times']:
   pixels=e.unwrapped._render().astype(np.float32)/255.
   assert np.max(np.abs(pixels-pixels*.85))>.01
 e.close();return np.array(trace),baseline
rows=[]
for seed in P['execution_seeds']:
 z=np.load(R/'execute'/f'{seed}_ood_native.npz');a=z['trace'];out={}
 for k in ['nominal','gain','friction','both','both_contrast']:
  out[k],baseline=run(seed,a[:,6:8],k)
 np.testing.assert_allclose(out['both'],a[:,:6],atol=1e-9,rtol=0)
 np.testing.assert_allclose(out['both'],out['both_contrast'],rtol=0,atol=1e-9)
 d=lambda x,y:float(np.linalg.norm(out[x][:,2:4]-out[y][:,2:4],axis=1).max())
 rows.append(dict(seed=seed,baseline_shape_frictions=baseline,gain_only_max_object_xy_delta=d('gain','nominal'),friction_only_max_object_xy_delta=d('friction','nominal'),adding_friction_to_gain_max_object_xy_delta=d('both','gain'),combined_max_object_xy_delta=d('both','nominal'),contrast_max_state_delta=float(abs(out['both']-out['both_contrast']).max())))
(R/'physical_qualification.json').write_text(json.dumps(rows,indent=2))
for k in list(rows[0])[2:]:
 x=np.array([r[k] for r in rows]);print(k,'mean',x.mean(),'max',x.max(),'n_gt_1px',sum(x>1))
