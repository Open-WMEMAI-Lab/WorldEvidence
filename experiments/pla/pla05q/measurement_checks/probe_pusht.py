"""Inspect the invisible-bar PushT interface using ground-truth-directed probes."""
import os, pathlib,sys,importlib.util,json,hashlib
os.environ.setdefault("SDL_VIDEODRIVER","dummy")
os.environ.setdefault("SDL_AUDIODRIVER","dummy")
import numpy as np
import gymnasium as gym
import stable_worldmodel
from PIL import Image
R=pathlib.Path(__file__).resolve().parent
p=R.parent/'preplay_reacher/stablewm/stable_worldmodel/envs/pusht/env.py'
s=importlib.util.spec_from_file_location('stable_worldmodel.envs.pusht.env',p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
w=R/'upstream/preplaywm/ood_wrappers.py';s=importlib.util.spec_from_file_location('original_ood_wrappers',w);ood=importlib.util.module_from_spec(s);s.loader.exec_module(ood)
d=json.loads((R/'source/suites/pusht_2b_ood_invisible_bar_truepush.json').read_text())
protocol=json.loads((R/'probe_protocol.json').read_text())
class Refresh(ood.OODPushTWrapper):
    def step(self,a):
        o,r,term,trunc,i=super().step(a)
        u=self.env.unwrapped
        x=u._get_obs()
        # Report coherent post-wrapper observation and terminal predicate.
        o={'state':x.copy(),'proprio':np.r_[x[:2],x[-2:]]}
        i=u._get_info()
        term,dist=u.eval_state(u.goal_state,x)
        return o,-dist,term,trunc,i
class FramePush(m.PushT):
    def __init__(self,*a,capture=False,**kw):
        super().__init__(*a,**kw);self.capture=capture;self.before_rollback_rgb=None
    def step(self,a):
        o,rew,term,tr,i=super().step(a)
        if self.capture:self.before_rollback_rgb=self.render().copy()
        return o,rew,term,tr,i
def run():
 rows=[];trajectories=[];chosen_example=None
 for idx,t in enumerate(d['tasks']):
    cmd=np.array(t['bar_center'])-np.array(t['start_state'][:2]);cmd=cmd/(np.linalg.norm(cmd)+1e-12)
    per=[]
    for mode,cls in [('original',ood.OODPushTWrapper),('refreshed',Refresh)]:
      e=FramePush(capture=(idx==0 and mode=='original'));env=cls(e)
      # Reset using exact published task arrays; default shapes from SWM.
      o,info=e.reset(seed=0,options={'state':np.array(t['start_state']),'goal_state':np.array(t['goal_state'])})
      env.configure_ood(bar_center=t['bar_center'],bar_normal=t['bar_normal'],half_len=t['half_len'],half_thick=t['half_thick'],mass_mult=t['mass_mult'])
      start=e._get_obs().copy()
      tr=[start];n=0;prev=e.render().copy() if e.capture else None
      for k in range(protocol['steps_per_task']):
       hits0=env.ood_hits
       ob,reward,term,trunc,inf=env.step(cmd)
       truth=e._get_obs().copy()
       expected_term,expected_dist=e.eval_state(e.goal_state,truth)
       mismatch=np.array(ob['state'])-truth
       row={'task':idx,'method':mode,'step':k,'hit':int(env.ood_hits>hits0),'max_component_discrepancy':float(np.max(abs(mismatch))),'agent_xy_error_px':float(np.linalg.norm(mismatch[:2])),'agent_velocity_error_px_s':float(np.linalg.norm(mismatch[-2:])),'reward_abs_error':float(abs(reward+expected_dist)),'term_mismatch':bool(term!=expected_term)}
       rows.append(row);tr.append(truth);n+=row['hit']
       if e.capture and row['hit'] and chosen_example is None:
        actual=e.render().copy()
        chosen_example={'task':idx,'step':k,'before_step':prev,'underlying_before_rollback':e.before_rollback_rgb.copy(),'returned_live_rgb':actual,'returned_state':np.array(ob['state']).copy(),'true_state':truth.copy()}
       if e.capture:prev=e.render().copy()
      env.close();per.append(np.stack(tr))
    assert np.array_equal(per[0],per[1]),f'physical paths differ in task {idx}'
    trajectories.append(np.stack(per))
    if (idx+1)%10==0:print('contexts',idx+1,flush=True)
 results={}
 for name in ['original','refreshed']:
    rs=[r for r in rows if r['method']==name];hits=[r for r in rs if r['hit']]
    results[name]={'steps':len(rs),'hits':len(hits),'tasks_with_hit':len(set(r['task'] for r in hits)),'state_mismatch_steps':sum(r['max_component_discrepancy']>1e-10 for r in rs),'hit_state_mismatch_steps':sum(r['max_component_discrepancy']>1e-10 for r in hits),'mean_hit_xy_error_px':float(np.mean([r['agent_xy_error_px'] for r in hits])) if hits else None,'max_xy_error_px':max(r['agent_xy_error_px'] for r in rs),'mean_hit_velocity_error_px_s':float(np.mean([r['agent_velocity_error_px_s'] for r in hits])) if hits else None,'reward_mismatch_steps':sum(r['reward_abs_error']>1e-10 for r in rs),'term_mismatch_steps':sum(r['term_mismatch'] for r in rs)}
 out=R/'probe_results';out.mkdir(exist_ok=True)
 import csv
 with (out/'per_step.csv').open('w') as f:
    dw=csv.DictWriter(f,fieldnames=list(rows[0]));dw.writeheader();dw.writerows(rows)
 np.savez_compressed(out/'live_trajectories.npz',states=np.stack(trajectories))
 if chosen_example:
    np.savez_compressed(out/'source_example.npz',**chosen_example)
 receipt={'protocol':protocol,'tasks':50,'identical_live_state_trace_all_cases':True,'methods':results,'source_json_sha256':hashlib.sha256((R/'source/suites/pusht_2b_ood_invisible_bar_truepush.json').read_bytes()).hexdigest(),'original_wrapper_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),'swm_env_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'pymunk':__import__('pymunk').version}
 (out/'summary.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
if __name__=='__main__':run()
