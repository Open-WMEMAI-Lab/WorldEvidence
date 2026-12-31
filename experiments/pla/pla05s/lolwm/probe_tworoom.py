"""Inspect the source environment interface."""
import sys,pathlib,json,importlib.util
import numpy as np
import torch
from stable_worldmodel.envs.two_room.env import TwoRoomEnv
r=pathlib.Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("author_ood",r/"preplay_source/preplaywm/ood_wrappers.py")
oo=importlib.util.module_from_spec(sp);sp.loader.exec_module(oo)
class Compat(TwoRoomEnv):
 @property
 def agent_pos(self):return self.agent_position.numpy()
suite=json.loads((r.parent/"figure_q/pla05q_audit/source/suites/tworoom_2d_compound_crossdoor_glass.json").read_text())
out=[]
for idx,t in enumerate(suite["tasks"][:2]):
 env=Compat();w=oo.OODTwoRoomWrapper(env)
 goal=np.asarray(t['goal'],dtype=np.float32);start=np.asarray(t['start'],dtype=np.float32)
 w.reset(seed=603700+idx,options={'state':start,'target_state':goal,'variation':[]})
 c=t['obstacle']['center'];hw=t['obstacle']['half_w'];hh=t['obstacle']['half_h'];box=[c[0]-hw,c[1]-hh,c[0]+hw,c[1]+hh]
 assert np.array_equal(start,env.agent_pos) and env.wall_pos==t['wall_x'] and float(env.door_positions[0])==t['door_y']
 p=np.array([c[0],c[1]+hh+7],dtype=np.float32);env._set_state(p);before=env.render().copy()
 w.configure_ood(bar_box=box,visible=False);w.step(np.array([0.,-1.]))
 assert w.ood_hits==1 and np.array_equal(env.agent_pos,p) and np.array_equal(env.render(),before)
 w.configure_ood(bar_box=None,visible=False);w.step(np.array([0.,-1.]));assert np.linalg.norm(env.agent_pos-p)>0
 out.append({'case':idx,'rollback_match':True,'actual_rgb_match':True,'without_obstacle_moved':True})
print(json.dumps({'interface_probe_only':True,'checkpoint_run':False,'rows':out},indent=2))
