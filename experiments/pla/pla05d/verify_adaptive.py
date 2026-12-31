import json,numpy as np,gymnasium as gym,gym_pusht
from pathlib import Path
P=Path(__file__).resolve().parent;d=json.loads((P/'adaptive_vq/summary.json').read_text());rows=d['episodes'];assert len(rows)==48
checks=0
def ck(x):
 global checks
 assert x;checks+=1
err=0.;delta={}
for r in rows:
 z=np.load(P/'adaptive_vq'/f"{r['seed']}_{r['condition']}_{r['method']}.npz");a=z['trace'];ck(a.shape==(200,18));ck(np.isclose(a[:,12].max(),r['max_coverage']));ck(bool(a[:,13].max())==r['success_ever']);ck(bool(a[-1,13])==r['success_final']);ck(np.isclose(a[:,16].mean(),r['mean_track_error']))
 e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array');o,i=e.reset(seed=r['seed']);ck(np.array_equal(z['initial'],np.r_[i['pos_agent'],i['block_pose']]));g=float(z['g0'])
 for t,step in enumerate(a):
  e.unwrapped.k_p=step[17];pos=np.asarray(o['agent_pos'],float);ck(np.allclose(pos,step[1:3],rtol=0,atol=1e-10));ck(np.isclose(g,step[14],atol=1e-10))
  gain=np.clip(float(z['g0'])/g,.5,2.) if r['method']=='gain_compensated' else 1.
  ck(np.isclose(gain,step[15]));ck(np.allclose(np.clip(pos+gain*(step[3:5]-pos),0,512),step[5:7],atol=1e-10,rtol=0))
  o,rr,te,tr,i=e.step(step[5:7])
  computed=np.r_[i['pos_agent'],i['block_pose'],i['coverage'],float(i['is_success'])]
  ck(np.allclose(computed,step[7:14],atol=1e-10,rtol=0));err=max(err,float(np.max(abs(computed-step[7:14]))))
  q=step[5:7]-pos;dy=i['pos_agent']-pos
  if q@q>100:g=float(np.clip(.8*g+.2*np.clip((q@dy)/(q@q),.05,.8),.12,.8))
 e.close()
for c in ['constant','switching']:
 a=sorted([r for r in rows if r['condition']==c and r['method']=='native'],key=lambda x:x['seed'])
 b=sorted([r for r in rows if r['condition']==c and r['method']=='gain_compensated'],key=lambda x:x['seed'])
 delta[c]={}
 for k in ['max_coverage','final_coverage','mean_track_error','success_ever','success_final']:
  v=np.array([r[k] for r in b],float)-np.array([r[k] for r in a],float)
  delta[c][k]=[float(v.mean()),*np.quantile(np.random.default_rng(8550).choice(v,(10000,len(v)),replace=True).mean(1),[.025,.975]).tolist()]
r={'episodes':len(rows),'replayed_steps':len(rows)*200,'assertions':checks,'max_error':err,'paired_effects':delta}
(P/'adaptive_verify.json').write_text(json.dumps(r,indent=2));print(r)
