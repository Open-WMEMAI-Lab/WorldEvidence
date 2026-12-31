"""WorldEvidence PLA05F: native policy, physical branches and separate deployment."""
import os,sys,copy,json,time,hashlib,argparse
from pathlib import Path
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
import joblib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'pla07'))
from native_budget import load, gain_source, gym, gym_pusht
P=json.loads((ROOT/'protocol.json').read_text())
G0,TH,N=gain_source()
T=P['decision_times']; H=P['horizon']
def make_env(seed):
 e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
 o,i=e.reset(seed=seed)
 i['coverage']=e.unwrapped._get_coverage()
 return e,o,i,e.unwrapped.k_p
def factors(t,c):
 if c in ('nominal',):return 1,None
 if c=='switch':return (1 if t<40 else .5 if t<100 else 1 if t<160 else .75),None
 if c in ('ood','ood_contrast'):return (1 if t<25 else .65 if t<95 else .35 if t<155 else .85),(.7 if t>=95 else None)
 raise ValueError(c)
def regime(e,t,c,k):
 g,f=factors(t,c);e.unwrapped.k_p=k*g
 if f is not None:
  for s in list(e.unwrapped.block.shapes)+list(e.unwrapped.agent.shapes):s.friction=f
def st(info):return np.r_[info['pos_agent'],info['block_pose'],info['coverage']]
def obs_pixels(o,c):
 return np.asarray(o['pixels'],dtype=np.float32)/255*(.85 if c=='ood_contrast' else 1)
def features(o,c,hh,g):
 # hh: 4 preceding commands, measured old/new positions, tracking residual
 img=obs_pixels(o,c)
 pool=img.reshape(8,12,8,12,3).mean((1,3)).reshape(-1)
 x=np.r_[np.asarray(o['agent_pos'])/512,g,np.array(hh[-5:]).ravel()/512]
 assert len(x)==38
 return np.r_[x,pool]
def held(t):return any(a<=t<b for a,b in P['observational_hold_steps'])
def advance(e,o,info,k,t,c,m,pre,post,g,history,comp,device):
 regime(e,t,c,k)
 pos=np.asarray(o['agent_pos']).copy()
 b={'observation.image':torch.tensor(obs_pixels(o,c),dtype=torch.float32).permute(2,0,1),'observation.state':torch.tensor(pos,dtype=torch.float32)}
 # Inspect native queue before select_action, which populates its genuine history every step.
 from lerobot.utils.constants import ACTION
 query=int(len(m._queues[ACTION])==0)
 raw=post(m.select_action(pre(b))).detach().cpu().squeeze(0).numpy()
 assert raw.shape==(2,) and np.isfinite(raw).all()
 desired=np.clip(raw,0,512)
 gain=float(np.clip(G0/g,.5,2)) if comp else 1.
 cmd=np.clip(pos+gain*(desired-pos),0,512)
 if held(t):cmd=pos.copy()
 o,r,terminated,truncated,i=e.step(cmd)
 x=np.asarray(o['agent_pos']).copy();q=cmd-pos;dy=x-pos
 resid=float(np.linalg.norm(dy-G0*(desired-pos)))
 oldg=g
 if q@q>100:g=float(np.clip(.8*g+.2*np.clip((q@dy)/(q@q),.05,.8),.12,.8))
 history.append(np.r_[cmd,pos,x,resid])
 row=np.r_[st(i),cmd,desired,raw,oldg,gain,resid,query,int(comp),int(held(t)),int(i['is_success']),i['n_contacts'],e.unwrapped.k_p/k]
 return o,i,g,row
# Trace columns: pusher x/y, object x/y/angle, coverage, cmd x/y, desired x/y,
# raw x/y, gain estimate, applied gain, tracking error, native query, comp, hold, success, contacts, kp ratio.
def replay_prefix(seed,c,prefix):
 e,o,i,k=make_env(seed)
 for t,z in enumerate(prefix):
  regime(e,t,c,k); o,_,_,_,i=e.step(z[6:8])
  np.testing.assert_allclose(st(i),z[:6],rtol=0,atol=1e-9)
 return e,o,i,k
def atomic(path,**kw):
 if path.exists():raise RuntimeError('refusing overwrite '+str(path))
 a=path.with_suffix('.tmp.npz'); np.savez_compressed(a,**kw);os.replace(a,path)
def branch_context(seed,c,m,pre,post,device):
 torch.manual_seed(seed)
 if device=='cuda':torch.cuda.manual_seed_all(seed)
 e,o,i,k=make_env(seed);m.reset();g=G0;hist=[];prefix=[]
 initial=st(i); rng=np.random.default_rng(seed+932)
 chosen={t:bool(rng.integers(2)) for t in T}
 feats=[]; images=[]; all_br=[]; branch_queries=[]
 for t in range(T[-1]+1):
  if t in T:
   feat=features(o,c,hist,g);feats.append(feat);images.append(o['pixels'].copy())
   queues=copy.deepcopy(m._queues)
   trng=torch.get_rng_state(); crng=torch.cuda.get_rng_state() if device=='cuda' else None
   alts=[]
   for mode in [False,True]:
    be,bo,bi,bk=replay_prefix(seed,c,prefix)
    np.testing.assert_array_equal(bo['pixels'],o['pixels'])
    np.testing.assert_allclose(st(bi),st(i),rtol=0,atol=1e-9)
    m._queues=copy.deepcopy(queues);torch.set_rng_state(trng)
    if crng is not None:torch.cuda.set_rng_state(crng)
    bg=g;bh=copy.deepcopy(hist);br=[]
    for j in range(t,t+P['branch_steps']):
     bo,bi,bg,row=advance(be,bo,bi,bk,j,c,m,pre,post,bg,bh,mode and j<t+P['intervention_steps'],device);br.append(row)
    be.close();alts.append(np.stack(br))
   all_br.append(alts)
   assert alts[0][:,15].sum()==alts[1][:,15].sum()==12
   # Exact policy observation queues and random state restored before actual behavior.
   m._queues=copy.deepcopy(queues);torch.set_rng_state(trng)
   if crng is not None:torch.cuda.set_rng_state(crng)
  comp=any(chosen[a] and a<=t<a+P['intervention_steps'] for a in T)
  o,i,g,row=advance(e,o,i,k,t,c,m,pre,post,g,hist,comp,device);prefix.append(row)
 e.close()
 return dict(initial=initial,prefix=np.stack(prefix),features=np.stack(feats),images=np.stack(images),branches=np.array(all_br),random_choices=np.array(list(chosen.values())))
def fit():
 d=[]
 for seed in P['training_seeds']:
  for c in P['training_conditions']:
   z=np.load(ROOT/'branch'/f'{seed}_{c}.npz')
   d.append((z['features'],z['branches']))
 X=np.concatenate([x for x,_ in d]);b=np.concatenate([y for _,y in d])
 short=b[:,1,19,5]-b[:,0,19,5];long=b[:,1,-10:,5].mean(1)-b[:,0,-10:,5].mean(1)
 for key,y,sl in [('early',short,slice(None)),('delayed',long,slice(None)),('delayed_state',long,slice(0,38))]:
  model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,max_features=.75,random_state=20261221,n_jobs=1).fit(X[:,sl],y)
  joblib.dump(model,ROOT/f'{key}.joblib')
 print('fit source-only',X.shape, 'short',short.mean(),'delayed',long.mean(),flush=True)
def run_execution(seed,c,method,m,pre,post,device,models):
 torch.manual_seed(seed)
 if device=='cuda':torch.cuda.manual_seed_all(seed)
 e,o,i,k=make_env(seed);initial=st(i);m.reset();g=G0;hist=[];trace=[];scores=[];feats=[];images=[];decision=False
 for t in range(H):
  if t in T:
   f=features(o,c,hist,g);feats.append(f);images.append(o['pixels'].copy())
   if method in models:
    score=float(models[method].predict(f[None,:38] if method=='delayed_state' else f[None])[0]);decision=score>0
   else:score=float(method=='always');decision=method=='always'
   scores.append([t,score,int(decision)])
  comp=decision and any(a<=t<a+P['intervention_steps'] for a in T)
  o,i,g,row=advance(e,o,i,k,t,c,m,pre,post,g,hist,comp,device);trace.append(row)
 e.close();z=np.stack(trace)
 assert z[:,15].sum()==46
 return dict(initial=initial,trace=z,scores=np.array(scores),features=np.array(feats),images=np.array(images))
def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['branch','fit','execute']);p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);p.add_argument('--threads',type=int,default=2);p.add_argument('--device',default='cpu')
 a=p.parse_args()
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 if a.mode=='fit':fit();return
 m,pre,post,mp=load('vqbet',a.device)
 models={k:joblib.load(ROOT/f'{k}.joblib') for k in ['early','delayed','delayed_state']} if a.mode=='execute' else {}
 out=ROOT/a.mode;out.mkdir(exist_ok=True)
 if a.mode=='branch':
  jobs=[(s,c) for s in P['training_seeds'] for c in P['training_conditions']]+[(s,c) for s in P['branch_test_seeds'] for c in P['branch_test_conditions']]
 else:jobs=[(s,c,method) for c in ['ood','nominal','switch','ood_contrast'] for s in P.get('execution_seeds_by_condition',{}).get(c,P['execution_seeds']) for method in P['methods']]
 for item in jobs[a.worker::a.workers]:
  path=out/('_'.join(map(str,item))+'.npz')
  if path.exists():continue
  now=time.monotonic()
  with torch.inference_mode():
   z=branch_context(*item,m,pre,post,a.device) if a.mode=='branch' else run_execution(*item,m,pre,post,a.device,models)
  atomic(path,**z)
  print(item,round(time.monotonic()-now,3), 'max/final' if a.mode=='execute' else 'branches', (float(z['trace'][:,5].max()),float(z['trace'][-1,5])) if a.mode=='execute' else z['branches'].shape,flush=True)
if __name__=='__main__':main()
