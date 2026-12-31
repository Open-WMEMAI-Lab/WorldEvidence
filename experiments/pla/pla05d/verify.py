import numpy as np,json,hashlib, pathlib, gymnasium as gym,gym_pusht,metaworld,mujoco,pickle
from collections import defaultdict
P=pathlib.Path(__file__).resolve().parent
checks=0; metrics={}; qual={}
def check(x):
 global checks
 assert x;checks+=1
def boot_delta(x,y):
 d=np.array(x,dtype=float)-np.array(y,dtype=float);r=np.random.default_rng(8550);return [float(d.mean()),*np.quantile(r.choice(d,(10000,len(d)),replace=True).mean(1),[.025,.975]).tolist()]
def vq_replay(seed,c,acts):
 e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array');o,i=e.reset(seed=seed);u=e.unwrapped;initial=np.r_[i['pos_agent'],i['block_pose']]
 if c=='mass':u.block.mass*=2;u.block.moment*=2
 if c=='contact_friction':
  for s in list(u.block.shapes)+list(u.agent.shapes):s.friction=.7
 if c=='weak_actuator':u.k_p*=.5
 z=[]
 for a in acts:
  o,r,t,tr,i=e.step(a);z.append(np.r_[i['pos_agent'],i['block_pose'],r,i['coverage'],float(i['is_success']),i['n_contacts']])
 e.close();return initial,np.stack(z)
for folder,n in [('vq_results',32),('vq_extension',80)]:
 s=json.loads((P/folder/'summary.json').read_text());check(len(s)==n)
 errors=[];qual[folder]={};steps=0
 for r in s:
  q=np.load(P/folder/f"{r['seed']}_{r['condition']}.npz")
  z=q['trace']; check(len(z)==r['steps']);check(bool(z[:,11].max())==r['success']);check(float(z[:,10].max())==r['max_coverage'])
  initial,z2=vq_replay(r['seed'],r['condition'],z[:,:2])
  check(np.array_equal(initial,q['initial']));check(np.allclose(z[:,4:],z2,atol=1e-10,rtol=0));steps+=len(z);errors.append(float(np.max(np.abs(z[:,4:]-z2))))
 for c in set(r['condition'] for r in s)-{'nominal'}:
  a=sorted([r for r in s if r['condition']=='nominal'],key=lambda x:x['seed']);b=sorted([r for r in s if r['condition']==c],key=lambda x:x['seed'])
  check([r['seed'] for r in a]==[r['seed'] for r in b])
  qual[folder][c]={'coverage_delta_vs_nominal':boot_delta([r['max_coverage'] for r in b],[r['max_coverage'] for r in a]),'success_delta_vs_nominal':boot_delta([r['success'] for r in b],[r['success'] for r in a])}
  if c in ('mass','contact_friction','weak_actuator'):
   shifts=[]
   for r in a:
    q=np.load(P/folder/f"{r['seed']}_nominal.npz");z=q['trace']
    init,z2=vq_replay(r['seed'],c,z[:,:2]);check(np.array_equal(init,q['initial']))
    shifts.append(float(np.max(np.linalg.norm(z[:,6:8]-z2[:,2:4],axis=1))))
   qual[folder][c]['same_action_max_body_translation_difference_px']={'per_seed':shifts,'mean':float(np.mean(shifts)),'count_above_1px':int(np.sum(np.array(shifts)>1))}
 metrics[folder]={'replayed':n,'steps':steps,'max_replay_error':max(errors)}
for folder,jsonname in [('mw','mw_summary.json'),('mw_initial_invalid','mw_initial_invalid_summary.json')]:
 s=json.loads((P/jsonname).read_text());check(len(s)==288);max_diff=0
 for r in s:
  z=np.load(P/folder/f"{r['task']}_{r['context']}_{r['condition']}_{r['repeat']}.npz")['rows']
  check(len(z)==r['n']);check(bool(z[:,44].max())==r['ever']);check(bool(z[-1,44])==r['final'])
  if r['condition']=='shift':
   b=np.load(P/folder/f"{r['task']}_{r['context']}_nominal_{r['repeat']}.npz")['rows']
   max_diff=max(max_diff,float(np.max(abs(z[0,:39]-b[0,:39]))))
 metrics[folder]={'episodes':len(s),'steps':sum(r['n'] for r in s),'initial_observation_max_difference':max_diff}
check(metrics['mw']['initial_observation_max_difference']==0);check(metrics['mw_initial_invalid']['initial_observation_max_difference']>0)
s=json.loads((P/'mw_sequential_summary.json').read_text());check(len(s)==48)
for r in s:
 z=np.load(P/'mw_sequential'/f"{r['task']}_{r['context']}_{r['repeat']}.npz")['trace']
 check(z.shape==(380,48));check(np.isfinite(z).all())
 for j in range(3):
  a=z[z[:,0]==j];check(len(a)==120);check(bool(a[:,-2].max())==r['stages'][j]['ever']);check(bool(a[-1,-2])==r['stages'][j]['final'])
 check(len(z[z[:,0]==-1])==20)
metrics['mw_sequential']={'episodes':len(s),'steps':sum(r['steps'] for r in s)}
d=np.load(P/'data_features.npz')
check(len(set(d['train'])&set(d['test']))==0);check(len(set(d['dev'])&set(d['test']))==0);check(len(set(d['dev'])&set(d['train']))==0)
check(len(d['episode'])==25650)
for r in json.loads((P/'data_audit_summary.json').read_text())['results']:
 z=np.load(P/f"data_diag_{r['target']}_{r['horizon']}.npz")
 check(len(z['idx'])==r['n_test'])
 for k,v in r['mse'].items():
  check(np.isclose(((z[k]-z['target'])**2).mean()*512**2,v))
for r in json.loads((P/'lewm_summary.json').read_text())['results']:
 for c in ['clean','contrast']:
  z=np.load(P/f"lewm_{r['model']}_{r['target']}_{c}.npz");check(np.isclose(((z['pred']-z['target'])**2).mean(),r[c]))
result={'checks':checks,'metrics':metrics,'qualification':qual,'data_sha256':{x.name:hashlib.file_digest(x.open('rb'),'sha256').hexdigest() for x in (P/'data').iterdir() if x.is_file()},'models_sha256':{str(x.relative_to(P)):hashlib.file_digest(x.open('rb'),'sha256').hexdigest() for x in [P/'vqbet/model.safetensors',P/'lewm_ckpt/weights.pt']}}
(P/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
