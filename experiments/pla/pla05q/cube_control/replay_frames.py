"""Render stored action prefixes in native MuJoCo, verify positions against archives."""
import run as r,numpy as np,json,pathlib
R=r.R;t=r.TASKS[0]
base=r.CubeEnv(env_type='single',ob_type='states',mode='task',terminate_at_goal=False,visualize_info=False,pixel_transparent_arm=False,width=224,height=224);base.reset(seed=2026122500);env=r.Wall(base)
rows=[('clean_direct','results/00_direct_wall0',False),('wall_direct','results/00_direct_wall1',True),('wall_detour','results/00_detour_wall1',True),('wall_drop_plan','ablation_results/00_drop_plan',True)]
out=R/'figures';out.mkdir(exist_ok=True);rep={}
for key,stem,wall in rows:
 p=R/stem;f=np.load(str(p)+'.npz'); actions=f['actions'];trace=f['trace'];r.reset(env,t,wall,2026122500)
 H=len(actions);steps=np.rint(np.linspace(0,H,5)).astype(int);imgs=[];actual=[]
 for i in range(H+1):
  E,C,*_=r.state(base);actual.append(np.r_[E,C])
  if i in steps:imgs.append(base.render())
  if i<H:env.step(actions[i])
 actual=np.stack(actual);error=np.max(np.linalg.norm(actual[:,:3]-trace[:,:3],axis=1));objerr=np.max(np.linalg.norm(actual[:,3:6]-trace[:,3:6],axis=1))
 rep[key]={'archived_steps':H,'rendered_steps':steps.tolist(),'max_effector_replay_difference_mm':float(1000*error),'max_cube_replay_difference_mm':float(1000*objerr),'archived_success':json.loads(pathlib.Path(str(p)+'.json').read_text())['success']}
 np.savez_compressed(out/(key+'_replay_frames.npz'),steps=steps,rgb=np.stack(imgs),replay_position=actual,stored_position=trace[:,:6])
 print(key,rep[key],flush=True)
(out/'replay_receipt.json').write_text(json.dumps(rep,indent=2))
env.close()
