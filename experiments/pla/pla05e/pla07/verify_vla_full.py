import numpy as np,gymnasium as gym,gym_pusht,json
from pathlib import Path
P=Path(__file__).resolve().parent;pro=json.loads((P/'vla_full_protocol.json').read_text())
group={};steps=0;checks=0;maxerr=0
def ck(x):
 global checks
 assert x;checks+=1
for c in pro['conditions']:
 for model in ['smolvla','act','vqbet']:
  vals=[]
  for seed in pro['seeds']:
   path=P/'vla_full'/f'{seed}_{c}.npz' if model=='smolvla' else P/'runs'/model/f'{seed}_{c}_native.npz'
   d=np.load(path);z=d['trace'];ck(z.shape[0]==200);h=z[:,11]>0
   vals.append([z[:,10].max(),z[-1,10],h.any(),h[-1],np.convolve(h.astype(int),np.ones(5),'valid').max()>=5])
   if model!='smolvla':continue
   e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array');o,i=e.reset(seed=seed);k=e.unwrapped.k_p
   ck(np.array_equal(d['initial'],np.r_[i['pos_agent'],i['block_pose']]))
   ck(np.array_equal(d['initial'],np.load(P/'runs'/'act'/f'{seed}_{c}_native.npz')['initial']))
   for t,a in enumerate(z):
    phase=0 if t<40 else 1 if t<100 else 2 if t<160 else 3
    e.unwrapped.k_p=k*([1,.5,1,.75][phase] if c=='switch' else 1)
    if c=='hold' and 54<=t<62:ck(np.array_equal(a[:2],o['agent_pos']))
    o,r,_,_,i=e.step(a[:2]);record=np.r_[i['pos_agent'],i['block_pose'],r,i['coverage'],int(i['is_success']),i['n_contacts'],e.unwrapped.k_p/k]
    er=float(np.max(np.abs(record-a[4:])));ck(er<1e-8);maxerr=max(maxerr,er);steps+=1
   e.close()
  vals=np.asarray(vals);group[model+':'+c]={'mean':vals.mean(0).tolist(),'individual':vals.tolist()}
out={'groups':group,'steps':steps,'checks':checks,'max_error':maxerr,'columns':['max_coverage','final_coverage','ever_success','final_success','sustained5']}
(P/'vla_full_verify.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v['mean'] for k,v in group.items()},indent=2));print('verified',steps,checks,maxerr)
