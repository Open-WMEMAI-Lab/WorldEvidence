from native_budget import ROOT,PROT,gain_source
import numpy as np,gymnasium as gym,gym_pusht,json,hashlib
G,TH,N=gain_source();count=0;steps=0;errmax=0
def check(x):
 global count
 assert x
 count+=1
def replay(seed,c,z):
 global steps,errmax
 e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
 o,i=e.reset(seed=seed);init=np.r_[i['pos_agent'],i['block_pose']];k=e.unwrapped.k_p
 records=[]
 for t,row in enumerate(z):
  phase=0 if t<40 else 1 if t<100 else 2 if t<160 else 3
  e.unwrapped.k_p=k*([1,.5,1,.75][phase] if c=='switch' else 1)
  x=o['agent_pos'].copy()
  if c=='hold' and 54<=t<62:check(np.allclose(row[:2],x,atol=1e-9,rtol=0))
  o,r,_,_,i=e.step(row[:2]);res=float(np.linalg.norm(o['agent_pos']-x-G*(row[:2]-x)))
  a=np.r_[i['pos_agent'],i['block_pose'],r,i['coverage'],int(i['is_success']),i['n_contacts'],res,e.unwrapped.k_p/k]
  records.append(a)
 e.close();return init,np.asarray(records)
def boot(d):
 d=np.asarray(d,dtype=float);r=np.random.default_rng(72918);return [float(d.mean()),*np.quantile(r.choice(d,(20000,len(d)),replace=True).mean(1),[.025,.975]).tolist()]
groups={};shift=[]
for name in ['act','vqbet']:
 m=['native','periodic','event'] if name=='act' else ['native']
 for c in PROT['conditions']:
  for method in m:
   data=[]
   for seed in PROT['seeds']:
    p=ROOT/'runs'/name/f'{seed}_{c}_{method}.npz';d=np.load(p);z=d['trace'];check(z.shape==(200,16));check(np.isfinite(z).all())
    i,rr=replay(seed,c,z);check(np.array_equal(i,d['initial']))
    target=z[:,[4,5,6,7,8,9,10,11,12,14,15]];err=float(np.max(np.abs(rr-target)));check(err<1e-8);errmax=max(errmax,err);steps+=len(z)
    if name=='act':
     q=np.flatnonzero(z[:,13])
     if method=='native':check(np.array_equal(q,[0,100]))
     else:
      check(len(q)==10);check(np.array_equal(q[::2],np.arange(0,200,40)))
      if method=='periodic':check(np.array_equal(q[1::2],np.arange(20,200,40)))
      else:
       for start,t in zip(q[::2],q[1::2]):
        candidates=[j for j in range(start+8,start+33) if z[j-1,14]>TH or j==start+32]
        check(t==candidates[0])
    h=z[:,11]>0;data.append([z[:,10].max(),z[-1,10],h.any(),h[-1],np.convolve(h.astype(int),np.ones(5),'valid').max()>=5,z[:,14].mean(),z[:,12].sum()])
    if name=='act' and method=='native' and c=='nominal':
     _,rr2=replay(seed,'switch',z)
     shift.append(float(np.linalg.norm(rr2[:,2:4]-rr[:,2:4],axis=1).max()))
    if c!='nominal':check(np.array_equal(d['initial'],np.load(ROOT/'runs'/name/f'{seed}_nominal_{method}.npz')['initial']))
   groups[(name,c,method)]=np.array(data)
summary={':'.join(k):{'n':len(v),'metrics_mean':v.mean(0).tolist(),'individual':v.tolist()} for k,v in groups.items()}
comparisons={}
for c in PROT['conditions']:
 v=groups['act',c,'event'];b=groups['act',c,'periodic'];comparisons[c]=[boot(v[:,i]-b[:,i]) for i in range(v.shape[1])]
out={'assertions':count,'replayed_steps':steps,'max_abs_error':errmax,'act_shift_max_translation':shift,'switch_qualification':int(np.sum(np.array(shift)>1)),'columns':['max_coverage','final_coverage','ever','final','sustained5','tracking','total_contact_count'],'groups':summary,'event_minus_periodic_bootstrap':comparisons}
(ROOT/'verification_budget.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='groups'},indent=2))
