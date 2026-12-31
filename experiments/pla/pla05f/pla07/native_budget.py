import os,sys,json,time,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
import gym_pusht
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
ROOT=Path(__file__).resolve().parent
PROT=json.loads((ROOT/'protocol.json').read_text())
def gain_source():
 d=np.load(ROOT.parent/'pla06/data_features.npz')
 x,a,e=d['state'],d['action'],d['episode']
 q=a[:-1]-x[:-1];dx=x[1:]-x[:-1];den=np.sum(q*q,axis=-1)
 mask=(e[:-1]==e[1:])&(den>100)&np.isin(e[:-1],d['train'])
 g0=float(np.median(np.sum(q[mask]*dx[mask],axis=1)/den[mask]))
 threshold=float(np.quantile(np.linalg.norm(dx[mask]-g0*q[mask],axis=1),.9))
 return g0,threshold,int(mask.sum())
def load(name,device):
 if name=='act':
  from lerobot.policies.act.modeling_act import ACTPolicy as Policy
  path=ROOT/'act'
 elif name=='vqbet':
  from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy as Policy
  path=ROOT.parent/'pla06/vqbet'
 else:
  from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy as Policy
  path=ROOT/'diffusion'
 cfg=PreTrainedConfig.from_pretrained(path,device=device)
 # Avoid redundant download/initialization: all parameters replaced by strict checkpoint load.
 if hasattr(cfg,'pretrained_backbone_weights'):cfg.pretrained_backbone_weights=None
 model=Policy.from_pretrained(path,config=cfg,strict=True).to(device).eval()
 pre,post=make_pre_post_processors(cfg,pretrained_path=str(path),preprocessor_overrides={'device_processor':{'device':device}})
 return model,pre,post,path
def batch(obs,condition):
 im=torch.tensor(obs['pixels']).permute(2,0,1).float()/255
 if condition=='contrast':im=im*.85
 return {'observation.image':im,'observation.state':torch.tensor(obs['agent_pos']).float()}
def run(model,pre,post,seed,condition,method,name,g0,threshold,device='cpu',horizon=200):
 torch.manual_seed(seed)
 if device=='cuda': torch.cuda.manual_seed_all(seed)
 env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
 obs,info=env.reset(seed=seed);initial=np.r_[info['pos_agent'],info['block_pose']]
 model.reset();kp0=env.unwrapped.k_p
 rows=[]; queried=False; prev_err=0.;t0=time.perf_counter()
 with torch.inference_mode():
  for t in range(horizon):
   phase=0 if t<40 else 1 if t<100 else 2 if t<160 else 3
   env.unwrapped.k_p=kp0*([1,.5,1,.75][phase] if condition=='switch' else 1)
   group=t%40; refresh=False
   if name=='act':
    if method=='native':refresh=t%100==0
    elif group==0:refresh=True;queried=False
    elif method=='periodic' and group==20:refresh=True
    elif method=='event' and not queried and group>=8 and (prev_err>threshold or group==32):refresh=True;queried=True
    if refresh:model.reset()
   raw=post(model.select_action(pre(batch(obs,condition)))).detach().cpu().squeeze(0).numpy()
   assert raw.shape==(2,) and np.isfinite(raw).all(),raw
   x=np.asarray(obs['agent_pos']).copy()
   act=np.clip(raw,0,512)
   if condition=='hold' and 54<=t<62:act=x.copy()
   obs,r,_,_,info=env.step(act)
   delta=np.asarray(obs['agent_pos'])-x
   prev_err=float(np.linalg.norm(delta-g0*(act-x)))
   rows.append(np.r_[act,raw,info['pos_agent'],info['block_pose'],r,info['coverage'],int(info['is_success']),info['n_contacts'],int(refresh),prev_err,env.unwrapped.k_p/kp0])
 env.close()
 z=np.stack(rows)
 return z,initial,time.perf_counter()-t0
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['act','vqbet','diffusion'],required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--out',default='runs');ap.add_argument('--seeds',nargs='+',type=int,default=PROT['seeds']);ap.add_argument('--conditions',nargs='+',default=list(PROT['conditions']));ap.add_argument('--methods',nargs='+');ap.add_argument('--threads',type=int,default=2);ap.add_argument('--horizon',type=int,default=200);a=ap.parse_args()
 torch.set_num_threads(a.threads)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 g0,threshold,n=gain_source();m,pre,post,path=load(a.model,a.device)
 out=ROOT/a.out/a.model;out.mkdir(parents=True,exist_ok=True)
 methods=a.methods or (list(PROT['act_modes']) if a.model=='act' else ['native'])
 meta={'checkpoint':str(path.name),'parameters':sum(p.numel() for p in m.parameters()),'sha256':hashlib.file_digest((path/'model.safetensors').open('rb'),'sha256').hexdigest(),'gain':g0,'threshold':threshold,'source_count':n,'device':a.device,'seeds':a.seeds,'conditions':a.conditions,'methods':methods,'horizon':a.horizon,'threads':a.threads,'config':json.loads((path/'config.json').read_text())}
 mp=out/'metadata.json'
 if mp.exists():assert json.loads(mp.read_text())==meta
 else:mp.write_text(json.dumps(meta,indent=2))
 for seed in a.seeds:
  for c in a.conditions:
   for mode in methods:
    p=out/f'{seed}_{c}_{mode}.npz'
    if p.exists():raise RuntimeError('refusing overwrite '+str(p))
    z,init,sec=run(m,pre,post,seed,c,mode,a.model,g0,threshold,a.device,a.horizon)
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,trace=z,initial=init);os.replace(tmp,p)
    hit=z[:,11]>0; sustained=bool(np.convolve(hit.astype(int),np.ones(5,dtype=int),'valid').max()>=5) if len(hit)>=5 else False
    print(json.dumps({'seed':seed,'condition':c,'method':mode,'seconds':sec,'max_coverage':float(z[:,10].max()),'final_coverage':float(z[-1,10]),'ever':bool(hit.any()),'sustained5':sustained,'final':bool(hit[-1]),'queries':int(z[:,13].sum()),'tracking':float(z[:,14].mean())}),flush=True)
if __name__=='__main__':main()
