"""Explore twenty additional control steps after first hit in ten fixed source cases, retaining the frozen controller."""
import run as r,inspect,json,numpy as np
R=r.R
src=inspect.getsource(r.episode)
src=src.replace("def episode(","def continued_episode(")
src=src.replace("phase='approach';grasp_wait=0;phase_age=0;trace=[];actions=[];images=[];events=0","phase='approach';grasp_wait=0;phase_age=0;trace=[];actions=[];images=[];events=0;first_hit=None")
src=src.replace("for i in range(BUDGET):","for i in range(BUDGET+21):")
a=src.index("        if np.linalg.norm(C-goal)<=.04:")
b=src.index("        phase_age+=1",a)
src=src[:a]+"""        if first_hit is None and np.linalg.norm(C-goal)<=.04 and i<=BUDGET:first_hit=i
        if first_hit is not None and i==first_hit+20 or first_hit is None and i==BUDGET:
            speed=float(np.linalg.norm(u._data.qvel[env._cube_qvel_adr:env._cube_qvel_adr+3]))
            dist=float(np.linalg.norm(C-goal))
            return dict(first_success=first_hit if first_hit is not None else -1,has_first_hit=first_hit is not None,terminal_distance=dist,gripper_driver_normalized=opening,gripper_contact=contact,cube_linear_speed=speed,inside_after20=bool(first_hit is not None and dist<=.04),released_stable_after20=bool(first_hit is not None and dist<=.04 and opening<.1 and contact<.1 and speed<.02),hits=env.ood_hits,detours=nav.route_count,trace=np.array(trace),actions=np.array(actions),frames=images)
"""+src[b:]
exec(src,r.__dict__)
def main():
 base=r.CubeEnv(env_type='single',ob_type='states',mode='task',terminate_at_goal=False,visualize_info=False,pixel_transparent_arm=False,width=224,height=224);base.reset(seed=2026122500);env=r.Wall(base)
 out=R/'durability_results';out.mkdir(exist_ok=True)
 for j in range(0,50,5):
  t=r.TASKS[j]
  for mode,wall in [('direct',False),('direct',True),('detour',True)]:
   tag=f'{j:02d}_{mode}_wall{int(wall)}'
   res=r.continued_episode(env,t,mode,wall,seed=2026122500+j,frames=False)
   tr=res.pop('trace');ac=res.pop('actions');res.pop('frames')
   prior=np.load(R/'results'/(tag+'.npz'));orig=json.loads((R/'results'/(tag+'.json')).read_text())
   n=min(len(prior['actions']),len(ac));delta=float(np.max(np.abs(prior['actions'][:n]-ac[:n]))) if n else 0.
   np.savez_compressed(out/(tag+'.npz'),trace=tr,actions=ac)
   (out/(tag+'.json')).write_text(json.dumps(dict(case=j,mode=mode,wall=wall,primary_first_hit=orig['first_success'],max_action_prefix_difference=delta,**res),indent=2))
   print(tag,res,flush=True)
 env.close()
if __name__=='__main__':main()
