import json,numpy as np,torch,gymnasium as gym,gym_pusht,time
from pathlib import Path
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
from lerobot.policies.factory import make_pre_post_processors
P=Path(__file__).resolve().parent;torch.set_num_threads(2)
d=np.load(P/'data_features.npz');x,a,e=d['state'],d['action'],d['episode'];q=a[:-1]-x[:-1];dx=x[1:]-x[:-1];den=np.sum(q*q,axis=-1)
mask=(e[:-1]==e[1:])&(den>100)&np.isin(e[:-1],d['train']);g0=float(np.median(np.sum(q[mask]*dx[mask],axis=1)/den[mask]))
cfg=PreTrainedConfig.from_pretrained(P/'vqbet',device='cpu')
m=VQBeTPolicy.from_pretrained(P/'vqbet',config=cfg,strict=True).eval()
pre,post=make_pre_post_processors(cfg,pretrained_path=str(P/'vqbet'),preprocessor_overrides={'device_processor':{'device':'cpu'}})
out=P/'adaptive_vq';out.mkdir(exist_ok=True);summ=[]
for seed in range(10301,10313):
 for condition in ['constant','switching']:
  for method in ['native','gain_compensated']:
   torch.manual_seed(seed);env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array');o,info=env.reset(seed=seed);initial=np.r_[info['pos_agent'],info['block_pose']];g=g0;kp0=env.unwrapped.k_p;rows=[];m.reset()
   with torch.inference_mode():
    for step in range(200):
     phase=0 if step<40 else 1 if step<100 else 2 if step<160 else 3
     env.unwrapped.k_p=kp0*([1,.5,1,.75][phase] if condition=='switching' else 1)
     pos=np.asarray(o['agent_pos'],dtype=float)
     batch={'observation.image':torch.tensor(o['pixels']).permute(2,0,1).float()/255,'observation.state':torch.tensor(pos).float()}
     desired=np.clip(post(m.select_action(pre(batch))).squeeze(0).numpy(),0,512)
     gain=np.clip(g0/g,.5,2.) if method=='gain_compensated' else 1.
     command=np.clip(pos+gain*(desired-pos),0,512)
     o,r,t,tr,info=env.step(command);newpos=np.asarray(o['agent_pos'],dtype=float)
     q=command-pos;dy=newpos-pos;err=float(np.linalg.norm(dy-g0*(desired-pos)))
     oldg=g
     if q@q>100:g=float(np.clip(.8*g+.2*np.clip((q@dy)/(q@q),.05,.8),.12,.8))
     rows.append(np.r_[phase,pos,desired,command,newpos,info['block_pose'],info['coverage'],float(info['is_success']),oldg,gain,err,env.unwrapped.k_p])
   z=np.stack(rows);np.savez_compressed(out/f'{seed}_{condition}_{method}.npz',trace=z,initial=initial,g0=g0,kp0=kp0)
   res={'seed':seed,'condition':condition,'method':method,'max_coverage':float(z[:,12].max()),'success_ever':bool(z[:,13].max()),'final_coverage':float(z[-1,12]),'success_final':bool(z[-1,13]),'mean_track_error':float(z[:,16].mean()),'phase_track_error':[float(z[z[:,0]==p,16].mean()) for p in range(4)]}
   summ.append(res);print(res,flush=True);env.close()
(out/'summary.json').write_text(json.dumps({'source_gain':g0,'n_source_transitions':int(mask.sum()),'episodes':summ},indent=2))
