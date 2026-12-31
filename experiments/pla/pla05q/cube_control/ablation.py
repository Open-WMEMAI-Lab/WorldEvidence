"""Explore one-action consumption from the retained route in the same source cases."""
import argparse,json,numpy as np
import run as r
R=r.R
BaseNav=r.Nav
class DropPlan(BaseNav):
    def target(self,E,goal):
        t=super().target(E,goal)
        if self.plan:
            # Execute the same first route action, then discard the remaining waypoints;
            # subsequent controller invocation goes back to direct goal feedback.
            self.plan=[]
        return t
def main():
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=50);a=p.parse_args()
 r.Nav=DropPlan
 base=r.CubeEnv(env_type='single',ob_type='states',mode='task',terminate_at_goal=False,visualize_info=False,pixel_transparent_arm=False,width=224,height=224);base.reset(seed=2026122500);env=r.Wall(base)
 out=R/'ablation_results';out.mkdir(exist_ok=True)
 for j in range(a.start,a.stop):
  t=r.TASKS[j];tag=f'{j:02d}_drop_plan'
  res=r.episode(env,t,'detour',True,seed=2026122500+j,frames=(j==0))
  arr={k:res.pop(k) for k in ['trace','actions','frames']}
  np.savez_compressed(out/(tag+'.npz'),trace=arr['trace'],actions=arr['actions'])
  if arr['frames']:np.savez_compressed(out/(tag+'_frames.npz'),steps=np.array([x[0] for x in arr['frames']]),rgb=np.stack([x[1] for x in arr['frames']]))
  (out/(tag+'.json')).write_text(json.dumps(dict(case=j,ep_idx=t['ep_idx'],step_idx=t['step_idx'],mode='drop_plan',wall=True,**res),indent=2))
  print(tag,res,flush=True)
 env.close()
if __name__=='__main__':main()
