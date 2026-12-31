"""Evaluate fixed state-feedback detours on the PreplayWM Reacher invisible-arc suite.
Run 50 tasks for 120 steps using joint positions, velocities and goals;
obstacle geometry and collision flags are excluded from controller inputs."""
import pathlib,json,hashlib,sys,types,importlib.util
import numpy as np
import gymnasium as gym
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R/'stablewm'))
import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.dmcontrol');ns.__path__=[str(R/'stablewm/stable_worldmodel/envs/dmcontrol')];sys.modules[ns.__name__]=ns
sp=importlib.util.spec_from_file_location('author_ood',R/'upstream/preplaywm/ood_wrappers.py');oo=importlib.util.module_from_spec(sp);sp.loader.exec_module(oo)
def wrap(x):return ((x+np.pi)%(2*np.pi))-np.pi
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Control:
 def __init__(self,method,goal,start):
  self.method=method;self.goal=goal.copy();self.still=0;self.prior=start.copy();self.detour_target=None;self.trigger=None
 def act(self,q,v,step):
  # Only observed state and fixed goal. Commit to opposite shoulder winding after persistent observed stall.
  if self.method=='stall_reverse' and self.detour_target is None:
   stalled=np.linalg.norm(wrap(q-self.prior))<1e-3 and np.linalg.norm(v)<1e-3 and np.linalg.norm(wrap(self.goal-q))>.15
   self.still=self.still+1 if stalled else 0
   if self.still>=4:
    short=float(wrap(self.goal[0]-q[0]));direction=1. if short>=0 else -1.
    self.detour_target=q[0]+short-direction*2*np.pi;self.trigger=step
  err=wrap(self.goal-q)
  if self.detour_target is not None:err[0]=self.detour_target-q[0]
  self.prior=q.copy()
  return np.clip(4.*err-.5*v,-1.,1.)
def main():
 p=R/'data/reacher_2b_ood_invisible_arc.json';data=json.loads(p.read_text());assert len(data['tasks'])==50
 env=gym.make(data['env_id'],disable_env_checker=True);raw=env.unwrapped;wrapper=oo.OODReacherWrapper(env);rs=[];all_actions=[];all_states=[]
 for idx,task in enumerate(data['tasks']):
  goal=np.array(task['goal_qpos']);start=np.array(task['start_qpos'])
  for method in ('direct','stall_reverse'):
   wrapper.reset(seed=5026,options={'state':np.r_[start,task['start_qvel']]})
   wrapper.configure_ood(arc_theta=task['stop_center'],arc_half_ang=task['stop_half'],arc_r_min=task['barrier_r_min'],damping_mult=task['damping_mult'])
   phy=raw.env.physics;assert np.array_equal(phy.data.qpos,start)
   c=Control(method,goal,start);path=[phy.data.qpos.copy()];acts=[]
   for t in range(120):
    a=c.act(phy.data.qpos.copy(),phy.data.qvel.copy(),t);wrapper.step(a.astype(np.float64));path.append(phy.data.qpos.copy());acts.append(a)
   errors=np.linalg.norm(wrap(np.array(path)-goal),axis=-1)
   rs.append({'task':idx,'method':method,'final_qpos_error_rad':float(errors[-1]),'min_qpos_error_rad':float(errors.min()),'final_success_0p15rad':bool(errors[-1]<=.15),'ever_success_0p15rad':bool(errors.min()<=.15),'stall_trigger_step':c.trigger,'contacts':wrapper.ood_hits});all_states.append(path);all_actions.append(acts)
  print('task',idx,rs[-2]['final_qpos_error_rad'],rs[-1]['final_qpos_error_rad'],flush=True)
 env.close()
 o={'source_suite_sha256':sha(p),'tasks':50,'physical_steps_per_task':120,'comparison':'same privileged feedback and goal, direct shortest winding versus four-block observed stall triggers alternative shoulder winding; no hidden obstacle or contact flags to policy; no learned model','suite_note':'same published public suite as independent earlier wrapper consistency audit; no tuning on performance outcomes; not unseen cohort or a native SOTA reproduction','local_success_threshold_rad':.15,'methods':{}}
 for m in ('direct','stall_reverse'):
  a=[r for r in rs if r['method']==m];o['methods'][m]={k:float(np.mean([r[k] for r in a])) for k in ['final_qpos_error_rad','min_qpos_error_rad','contacts']};o['methods'][m]['final_success_count']=int(sum(r['final_success_0p15rad'] for r in a));o['methods'][m]['ever_success_count']=int(sum(r['ever_success_0p15rad'] for r in a));o['methods'][m]['triggered_tasks']=int(sum(r['stall_trigger_step'] is not None for r in a))
 a=np.array([r['final_qpos_error_rad'] for r in rs if r['method']=='direct']);b=np.array([r['final_qpos_error_rad'] for r in rs if r['method']=='stall_reverse']);dif=a-b;br=np.random.default_rng(20261225).integers(0,50,(10000,50));o['paired_terminal_reduction_rad_mean']=float(dif.mean());o['paired_terminal_reduction_rad_ci95']=np.quantile(dif[br].mean(1),[.025,.975]).tolist()
 (R/'state_detour_summary.json').write_text(json.dumps(o,indent=2));(R/'state_detour_episodes.json').write_text(json.dumps(rs,indent=2));np.savez_compressed(R/'state_detour_trajectories.npz',states=np.array(all_states).reshape(50,2,121,2),actions=np.array(all_actions).reshape(50,2,120,2));print(json.dumps(o,indent=2))
if __name__=='__main__':main()
