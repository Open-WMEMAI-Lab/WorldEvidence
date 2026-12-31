"""Replay complete episodes with fresh original simulator; recompute all metrics without model predictions."""
import pathlib,sys,types,hashlib,json,importlib.util,os,numpy as np
os.environ.setdefault('SDL_VIDEODRIVER','dummy');os.environ.setdefault('SDL_AUDIODRIVER','dummy')
D=pathlib.Path(__file__).resolve().parent;R=D.parents[1];A=R/'matched_pusht';S=A/'stable_small';sys.path.insert(0,str(S));import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.pusht');ns.__path__=[str(S/'stable_worldmodel/envs/pusht')];sys.modules[ns.__name__]=ns
from stable_worldmodel.envs.pusht.env import PushT
w=A/'pla05q_audit/upstream_snippets/ood_wrappers.py';sp=importlib.util.spec_from_file_location('preplay_ood',w);ood=importlib.util.module_from_spec(sp);sp.loader.exec_module(ood)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
P=json.loads((D/'PROTOCOL.json').read_text());q=A/'pla05q_audit/source/suites/pusht_2b_ood_invisible_bar_truepush.json';assert sha(q)==P['suite_sha256'];tasks=json.loads(q.read_text())['tasks']
rows=[]
for path in sorted((D/'results').glob('*.json')):
 r=json.loads(path.read_text());t=tasks[r['case']];blocked=r['blocked'];goal=np.asarray(t['goal_state']);assert goal.tolist()==r['source_goal'];actions=np.asarray(r['controls'],np.float32);assert actions.shape==(100,2)
 raw=PushT(resolution=224);env=ood.OODPushTWrapper(raw)
 try:
  env.reset(seed=260625,options={'state':np.asarray(t['start_state'],float),'goal_state':goal});env.configure_ood(bar_center=t['bar_center'] if blocked else None,bar_normal=t['bar_normal'] if blocked else None,half_len=t['half_len'],half_thick=t['half_thick'],mass_mult=1.)
  states=[raw._get_obs().copy()];frames=[raw.render().copy()];contacts=[];hits=[]
  for i,a in enumerate(actions):
   old=env.ood_hits;env.step(a);hits.append(env.ood_hits-old);contacts.append(int(raw.n_contact_points));states.append(raw._get_obs().copy())
   if (i+1)%5==0:frames.append(raw.render().copy())
  frames.append(raw._goal.copy());states=np.asarray(states);f=np.load(path.with_suffix('.npz'))['frames'];assert np.array_equal(frames,f) and np.array_equal(states,r['states']) and contacts==r['contacts'] and hits==r['barrier_hits']
  err=np.linalg.norm(states[:,:4]-goal[:4],axis=1);ang=np.abs((states[:,4]-goal[4]+np.pi)%(2*np.pi)-np.pi);s=(err<20)&(ang<np.pi/9);assert r['terminal_success']==bool(s[-1]) and r['ever_success']==bool(s.any()) and r['sustained_final10']==bool(s[-10:].all()) and abs(r['terminal_joint_position_error_px']-err[-1])<1e-10
  raw_p=np.asarray(r['raw_unclipped_proposals'],np.float32).reshape(100,2);assert np.array_equal(np.clip(raw_p,-1,1),actions)
  rows.append({k:r[k] for k in ['case','blocked','terminal_success','ever_success','sustained_final10','terminal_joint_position_error_px','first_hit_command','frozen_hash']}|{'barrier_hits':sum(hits),'contacts':sum(contacts),'trace_sha256':sha(path)})
 finally:env.close()
groups={}
for b in [False,True]:
 a=[r for r in rows if r['blocked']==b];groups[str(b)]={'n':len(a),'terminal':sum(r['terminal_success'] for r in a),'ever':sum(r['ever_success'] for r in a),'sustained':sum(r['sustained_final10'] for r in a),'mean_terminal_error':float(np.mean([r['terminal_joint_position_error_px'] for r in a])) if a else None,'mean_barrier_hits':float(np.mean([r['barrier_hits'] for r in a])) if a else None}
paired=sorted(set(r['case'] for r in rows if r['blocked']) & set(r['case'] for r in rows if not r['blocked']))
out={'status':'PASS','verified_episodes':len(rows),'original_controls':100*len(rows),'exact_physics_replay_controls':100*len(rows),'paired_cases':paired,'groups':groups,'details':rows,'scope':'Stored executed controls independently replayed in native environment, exact physical state/contact/barrier and RGB checks; neural policy not independently rerun for full suite.'}
(D/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='details'})
