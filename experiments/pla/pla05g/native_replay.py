import os,sys,pathlib,json,hashlib,time
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
ROOT=pathlib.Path(__file__).resolve().parent
os.environ['LIBERO_CONFIG_PATH']=str(ROOT/'native/config')
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,str(ROOT/'native/LIBERO'))
import numpy as np
import torch
from libero.libero.envs.env_wrapper import ControlEnv
from libero.libero import benchmark
torch.set_num_threads(1)
def vec(obs):
 # exact author quaternion semantics, no camera use; source OpenWAM action_pose.py
 q=torch.from_numpy(np.asarray(obs['robot0_eef_quat'],dtype=np.float32))
 q=q/torch.linalg.vector_norm(q).clamp_min(1e-8)
 xyz=q[:3]; w=q[3].clamp(-1,1); sin=torch.linalg.vector_norm(xyz)
 axis=xyz/sin.clamp_min(1e-8)*2*torch.atan2(sin,w) if sin>1e-8 else torch.zeros_like(xyz)
 return np.concatenate([obs['robot0_eef_pos'],axis.numpy(),obs['robot0_gripper_qpos']]).astype(np.float32)
def qualified(q,ref):
 # componentwise full trace comparison; physical units position m, rotation rad, finger qpos m
 errors=np.abs(q-ref)
 return bool(np.max(errors)<=0.001),errors.max(axis=0).tolist(),np.sqrt(np.mean(errors**2,axis=0)).tolist()
def observe(env):
 obs=env.env._get_observations()
 return vec(obs)
def predicates(env):
 goal=env.env.parsed_problem['goal_state']
 arr=np.array([bool(env.env._eval_predicate(g)) for g in goal],dtype=bool)
 assert bool(arr.all())==bool(env.check_success())
 return arr
def replay(env,state,actions,seed,refresh=False):
 env.seed(seed)
 env.reset()
 env.sim.set_state_from_flattened(state.copy())
 env.sim.forward()
 if refresh:
  ctr=env.robots[0].controller;ctr.update(force=True);ctr.reset_goal()
 env.env._update_observables(force=True)
 qs=[observe(env)]; gs=[predicates(env)]; actual=[env.sim.get_state().flatten().copy()]
 for action in actions:
  obs,reward,done,info=env.step(action.astype(np.float32,copy=False))
  qs.append(vec(obs));gs.append(predicates(env));actual.append(env.sim.get_state().flatten().copy())
 return np.array(qs),np.array(gs),np.array(actual)
def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=30);p.add_argument('--one',action='store_true');p.add_argument('--tasks',default='0,1,2,3,4,5,6,7,8,9');p.add_argument('--refresh',action='store_true');args=p.parse_args()
 sel=json.loads((ROOT/'selection.json').read_text())[:args.limit]
 meta=json.loads((ROOT/'source/dataset.json').read_text())
 suite=benchmark.get_benchmark('libero_10')()
 tasks={t.language:t for t in suite.tasks}
 assert set(tasks)=={t['prompt'] for t in meta['tasks']}
 env=None; current=-1; out=ROOT/'results'/('replay_refresh' if args.refresh else 'replay');out.mkdir(exist_ok=True)
 for group in sel:
  ctx=group['context']; tid=ctx['task_id']; cpath=ROOT/'data'/ctx['path']
  if tid not in set(map(int,args.tasks.split(','))): continue
  if not cpath.exists(): continue
  if current!=tid:
   if env is not None: env.close()
   task=tasks[meta['tasks'][tid]['prompt']]
   env=ControlEnv(bddl_file_name=str(ROOT/'native/LIBERO/libero/libero/bddl_files'/task.problem_folder/task.bddl_file),
    has_offscreen_renderer=False,use_camera_obs=False,has_renderer=False,ignore_done=True,hard_reset=True,control_freq=20)
   current=tid
  with np.load(cpath,allow_pickle=False) as f: state=f['simulator_state']
  goals=env.env.parsed_problem['goal_state']
  for row in group['samples']:
   fp=ROOT/'data'/row['path']; dest=out/f"{row['sample_id']:05d}.npz"; jf=dest.with_suffix('.json')
   if not fp.exists() or (dest.exists() and jf.exists()): continue
   with np.load(fp,allow_pickle=False) as f: actions=f['future_actions']; ref=f['observation.state']
   assert state.shape==env.sim.get_state().flatten().shape,(state.shape,env.sim.get_state().flatten().shape)
   q,g,s=replay(env,state,actions,ctx['context_id'],refresh=args.refresh)
   qualify,err,rmse=qualified(q,ref)
   np.savez_compressed(dest,q=q,goal=g,sim_state=s,reference=ref,actions=actions)
   data={'sample_id':row['sample_id'],'context_id':ctx['context_id'],'parent_id':ctx['parent_id'],'task_id':tid,'task_prompt':meta['tasks'][tid]['prompt'],'bddl_file':task.bddl_file,'goals':goals,'qualified':qualify,'max_abs':err,'rmse':rmse,'boundary_abs':np.abs(q[0]-ref[0]).tolist(),'steps':len(actions),'ever':bool(g.all(axis=1).any()),'final':bool(g[-1].all())}
   jf.write_text(json.dumps(data,indent=2)); print(json.dumps(data),flush=True)
   if args.one:return
 if env is not None:env.close()
if __name__=='__main__':main()
