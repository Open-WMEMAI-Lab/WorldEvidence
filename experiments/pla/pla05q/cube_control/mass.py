"""Evaluate the fixed state-feedback Cube controller on the original 2.5x mass suite and additional 4x mass extrapolation with the wall disabled."""
import pathlib,json,argparse,sys,numpy as np
import run as r
R=r.R;tasks=json.loads((R/'suites/ogbcube_2c_ood_2p5x_mass.json').read_text())['tasks']
def main():
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=50);a=p.parse_args()
 base=r.CubeEnv(env_type='single',ob_type='states',mode='task',terminate_at_goal=False,visualize_info=False,pixel_transparent_arm=False,width=224,height=224);base.reset(seed=2026122600);env=r.Wall(base)
 out=R/'mass_results';out.mkdir(exist_ok=True)
 for j in range(a.start,a.stop):
  t=tasks[j]
  for mass in [1.0,2.5,4.0]:
   case=dict(t,mass_mult=mass,bar_center=None,bar_normal=None,half_len=.085,half_thick=.012,z_max=.4)
   tag=f'{j:02d}_mass{mass:g}'
   res=r.episode(env,case,'direct',False,seed=2026122600+j,frames=(j==0))
   arr={k:res.pop(k) for k in ['trace','actions','frames']}
   np.savez_compressed(out/(tag+'.npz'),trace=arr['trace'],actions=arr['actions'])
   if arr['frames']:np.savez_compressed(out/(tag+'_frames.npz'),steps=np.array([x[0] for x in arr['frames']]),rgb=np.stack([x[1] for x in arr['frames']]))
   (out/(tag+'.json')).write_text(json.dumps(dict(case=j,ep_idx=t['ep_idx'],step_idx=t['step_idx'],mass=mass,native_body_mass=float(base._model.body_mass[env._cube_body_id]),native_body_inertia=base._model.body_inertia[env._cube_body_id].tolist(),**res),indent=2))
   print(tag,res,flush=True)
 env.close()
if __name__=='__main__':main()
