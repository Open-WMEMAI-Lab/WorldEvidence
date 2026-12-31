from native_budget import *
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
P=json.loads((ROOT/'branch_protocol.json').read_text())
def set_regime(env,t,c,kp0):
 phase=0 if t<40 else 1 if t<100 else 2 if t<160 else 3
 env.unwrapped.k_p=kp0*([1,.5,1,.75][phase] if c=='switch' else 1)
def state(info):return np.r_[info['pos_agent'],info['block_pose'],info['coverage']]
def render_features(obs):
 img=np.asarray(obs['pixels'],dtype=float)/255
 # fixed pooling of actual observation. No simulator object pose or target coverage in inputs.
 h,w=img.shape[:2]; assert h==96 and w==96
 return img.reshape(8,12,8,12,3).mean((1,3)).reshape(-1)
def make_env(seed):
 e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
 obs,info=e.reset(seed=seed);info['coverage']=e.unwrapped._get_coverage();return e,obs,info,e.unwrapped.k_p
def gen(seed,c,m,pre,post,g0):
 torch.manual_seed(seed)
 e,obs,info,kp0=make_env(seed);m.reset()
 states=[];acts=[];raws=[];features=[];images=[];obslist=[];err=[]
 with torch.inference_mode():
  for t in range(100):
   set_regime(e,t,c,kp0)
   if t in P['branch_times']:
    # state, 4 previous residuals, upcoming stale actions are accessible.
    features.append(np.r_[obs['agent_pos'],np.asarray(err[-4:]),np.asarray(acts[-4:]).flatten(),render_features(obs)])
    images.append(obs['pixels'].copy());obslist.append({'pixels':obs['pixels'].copy(),'agent_pos':obs['agent_pos'].copy()})
   states.append(state(info))
   a=post(m.select_action(pre(batch(obs,c)))).detach().cpu().squeeze(0).numpy();raws.append(a);a=np.clip(a,0,512)
   x=obs['agent_pos'].copy();obs,_,_,_,info=e.step(a);acts.append(a);err.append(np.linalg.norm(obs['agent_pos']-x-g0*(a-x)))
  states.append(state(info))
 e.close()
 states=np.asarray(states);acts=np.asarray(acts);raws=np.asarray(raws)
 outcomes=[];trajectories=[];candidate_actions=[]
 for j,t in enumerate(P['branch_times']):
  final=[]
  for mode in ('stale','fresh'):
   env,ob,inf,k=make_env(seed)
   for n,a in enumerate(acts[:t]):
    set_regime(env,n,c,k);ob,_,_,_,inf=env.step(a)
   assert np.max(np.abs(state(inf)-states[t]))<1e-9
   assert np.array_equal(ob['pixels'],images[j]),'image prefix mismatch'
   assert np.array_equal(ob['agent_pos'],obslist[j]['agent_pos'])
   m.reset();tr=[];cmd=[]
   with torch.inference_mode():
    for n in range(t,t+P['branch_horizon']):
     set_regime(env,n,c,k)
     a=acts[n] if mode=='stale' else np.clip(post(m.select_action(pre(batch(ob,c)))).detach().cpu().squeeze(0).numpy(),0,512)
     ob,_,_,_,inf=env.step(a);tr.append(state(inf));cmd.append(a)
   if mode=='stale':assert np.max(np.abs(np.asarray(tr)-states[t+1:t+1+P['branch_horizon']]))<1e-9
   final.append(state(inf)[-1]);trajectories.append(tr);candidate_actions.append(cmd);env.close()
  outcomes.append(final)
 return np.asarray(features),np.asarray(outcomes),states,acts,np.asarray(trajectories),np.asarray(candidate_actions),np.asarray(images)
def main():
 torch.set_num_threads(2);g0,th,n=gain_source();m,pre,post,_=load('act','cpu')
 out=ROOT/'branches';out.mkdir(exist_ok=True)
 for seed in P['source_seeds']+P['test_seeds']:
  for c in P['conditions']:
   p=out/f'{seed}_{c}.npz'
   if p.exists():continue
   f,y,states,acts,tr,cmd,imgs=gen(seed,c,m,pre,post,g0)
   dst=p.with_suffix('.tmp.npz');np.savez_compressed(dst,features=f,outcomes=y,prefix_states=states,prefix_actions=acts,branches=tr,candidate_actions=cmd,images=imgs);os.replace(dst,p)
   print(seed,c,'branch delta',(y[:,1]-y[:,0]).round(4).tolist(),flush=True)
if __name__=='__main__':main()
