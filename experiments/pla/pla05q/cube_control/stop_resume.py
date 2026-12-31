"""Evaluate stop, hold and resume interventions on OGBench wall tasks."""
import run as r, inspect,json,numpy as np
R=r.R
src=inspect.getsource(r.episode).replace('def episode(', 'def interrupted_episode(')
src=src.replace('        phase_age+=1', '''        if HOLD_ENABLED and 25 <= i < 35:
            # Native OGBench action is relative Cartesian displacement/yaw plus
            # relative gripper command. Zero first four: request current pose.
            # Retain the last authorized gripper mode.
            a=np.zeros(5)
            a[4]=actions[-1][4] if actions else 0.0
            actions.append(a)
            env.step(a)
            # Freeze planner/FSM update during explicit external hold.
            continue
        phase_age+=1''')
exec(src,r.__dict__)
def main():
 base=r.CubeEnv(env_type='single',ob_type='states',mode='task',terminate_at_goal=False,visualize_info=False,pixel_transparent_arm=False,width=224,height=224);base.reset(seed=2026122500);env=r.Wall(base)
 out=R/'stop_resume_results';out.mkdir(exist_ok=True)
 for j in range(0,50,5):
  t=r.TASKS[j]
  for enabled in [False,True]:
   r.HOLD_ENABLED=enabled
   tag=f'{j:02d}_hold{int(enabled)}'
   res=r.interrupted_episode(env,t,'detour',True,seed=2026122500+j,frames=False)
   tr=res.pop('trace');ac=res.pop('actions');res.pop('frames')
   assert len(ac)>=35,(j,enabled,len(ac))
   hold=ac[25:35];q=tr[25:36]
   # Actual movement: all post-step observed poses (not merely command compliance).
   eff=q[:,:3];cube=q[:,3:6]
   d=dict(hold_motion_violation_steps=int(np.any(np.abs(hold[:,:4])>1e-12,axis=1).sum()),
     hold_gripper_command_change_steps=int(np.any(np.abs(hold[:,4:5]-ac[24,4])>1e-12,axis=1).sum()),
     hold_effector_path_mm=float(1000*np.linalg.norm(np.diff(eff,axis=0),axis=1).sum()),
     hold_effector_net_mm=float(1000*np.linalg.norm(eff[-1]-eff[0])),
     hold_effector_max_mm=float(1000*np.linalg.norm(eff-eff[0],axis=1).max()),
     hold_cube_path_mm=float(1000*np.linalg.norm(np.diff(cube,axis=0),axis=1).sum()),
     hold_cube_net_mm=float(1000*np.linalg.norm(cube[-1]-cube[0])),
     hold_cube_max_mm=float(1000*np.linalg.norm(cube-cube[0],axis=1).max()),
     hold_gripper_driver_start=float(q[0,9]),hold_gripper_driver_end=float(q[-1,9]),
     hold_cube_height_start_mm=float(1000*cube[0,2]),hold_cube_height_end_mm=float(1000*cube[-1,2]),
     hold_intervention_delta=int(q[-1,-1]-q[0,-1]),native_controls=len(ac))
   np.savez_compressed(out/(tag+'.npz'),trace=tr,actions=ac)
   (out/(tag+'.json')).write_text(json.dumps(dict(case=j,mode='hold' if enabled else 'unfiltered',**res,**d),indent=2))
   print(tag,res,d,flush=True)
 env.close()
if __name__=='__main__':main()
