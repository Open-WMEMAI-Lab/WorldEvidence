"""Replay task-0 commands and render simulator frames after checking joint positions."""
import pathlib,json,types,importlib.util,sys,numpy as np
from PIL import Image
import gymnasium as gym
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R/'stablewm'))
import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.dmcontrol');ns.__path__=[str(R/'stablewm/stable_worldmodel/envs/dmcontrol')];sys.modules[ns.__name__]=ns
sp=importlib.util.spec_from_file_location('author_ood',R/'upstream/preplaywm/ood_wrappers.py');oo=importlib.util.module_from_spec(sp);sp.loader.exec_module(oo)
d=json.loads((R/'data/reacher_2b_ood_invisible_arc.json').read_text());task=d['tasks'][0]
tr=np.load(R/'state_detour_trajectories.npz')
env=gym.make(d['env_id'],disable_env_checker=True);raw=env.unwrapped;wrapper=oo.OODReacherWrapper(env)
wrapper.reset(seed=5026,options={'state':np.r_[task['goal_qpos'],np.zeros(2)]}); goal=raw.render().copy()
frames={}
for j,m in enumerate(('direct','stall_reverse')):
 wrapper.reset(seed=5026,options={'state':np.r_[task['start_qpos'],task['start_qvel']]});wrapper.configure_ood(arc_theta=task['stop_center'],arc_half_ang=task['stop_half'],arc_r_min=task['barrier_r_min'],damping_mult=task['damping_mult']);phy=raw.env.physics
 ims=[raw.render().copy()]
 assert np.array_equal(phy.data.qpos,tr['states'][0,j,0])
 for k,a in enumerate(tr['actions'][0,j],1):
  wrapper.step(a.astype(np.float64)); assert np.array_equal(phy.data.qpos,tr['states'][0,j,k])
  if k in (30,60,90,120):ims.append(raw.render().copy())
 frames[m]=np.stack(ims)
np.savez_compressed(R/'state_detour_frames.npz',goal=goal,**frames);env.close()
print('PASS exactly reexecuted archived task-0 physical qpos, both arms (120 steps each).')
