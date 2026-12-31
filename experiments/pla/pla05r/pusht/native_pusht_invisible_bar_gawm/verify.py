"""Independent source, candidate/control, native metrics and fresh physical replay audit."""
import sys,pathlib,json,hashlib,types,importlib.util,os,numpy as np
R=pathlib.Path(__file__).resolve().parent;O=R.parent/'matched_pusht';A=O/'pla05q_audit';SWM=O/'stable_small';P=json.loads((R/'protocol.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
os.environ.setdefault('SDL_VIDEODRIVER','dummy');os.environ.setdefault('SDL_AUDIODRIVER','dummy')
for line in (R/'frozen.sha256').read_text().splitlines():
 h,f=line.split();assert sha(R.parent/f)==h
C=R.parent/'native_pusht_invisible_bar_full';assert sha(C/'run.py')==P['same_episode_runner_sha256'] and sha(C/'protocol.json')==P['same_episode_protocol_sha256']
S=A/'source/suites'/P['source_suite'];assert sha(S)==P['source_sha256'];tasks=json.loads(S.read_text())['tasks'];assert sha(O/'run_pusht.py')==P['original_runner_sha256']
sys.path.insert(0,str(SWM));import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.pusht');ns.__path__=[str(SWM/'stable_worldmodel/envs/pusht')];sys.modules[ns.__name__]=ns
from stable_worldmodel.envs.pusht.env import PushT
wrapper=A/'upstream_snippets/ood_wrappers.py';assert sha(wrapper)==P['source_wrapper_sha256'];spec=importlib.util.spec_from_file_location('ood',wrapper);ood=importlib.util.module_from_spec(spec);spec.loader.exec_module(ood)
stats=O/'preplay_reacher/data/action_scalers_and_stats.json';s=json.loads(stats.read_text())['pusht'];mu=np.tile(np.array(s['action_mean'],np.float32),5);sd=np.tile(np.array(s['action_scale'],np.float32),5)
rows={};details=[]
for f in sorted((R/'results').glob('*/*_*.json')):
 if os.environ.get("VERIFY_MODEL") and f.parent.name!=os.environ["VERIFY_MODEL"]:continue
 x=json.loads(f.read_text());m=x['model'];i=x['case'];c=x['condition'];assert i in P['cases'] and m in P['model_order'] and c in P['conditions']
 t=tasks[i];g=np.array(t['goal_state']);q=np.array(x['states']);a=np.array(x['controls']);assert q.shape==(101,7) and a.shape==(100,2) and np.isfinite(q).all() and np.isfinite(a).all() and np.max(abs(a))<1.00001
 assert np.array_equal(g,x['source_goal']) and np.array_equal(t['start_state'],x['requested_source_start']) and np.array_equal(q[0],x['source_start'])
 cfg={k:t[k] for k in ('bar_center','bar_normal','half_len','half_thick','mass_mult')};assert cfg==x['source_bar']
 if c=='nominal':cfg['bar_center']=None;cfg['bar_normal']=None
 assert cfg==x['applied_bar']
 pos=np.linalg.norm(q[:,:4]-g[:4],axis=1);ang=np.abs((q[:,4]-g[4]+np.pi)%(2*np.pi)-np.pi);s=(pos<20)&(ang<np.pi/9)
 assert (bool(s[-1]),bool(s.any()),bool(s[-10:].all()))==(x['physical_success_final'],x['physical_success_ever'],x['physical_success_sustained_final10'])
 for n,v in [('terminal_joint_position_error_px',pos[-1]),('terminal_block_center_error_px',np.linalg.norm(q[-1,2:4]-g[2:4])),('terminal_block_angle_error_rad',ang[-1])]:assert abs(x[n]-v)<1e-8
 assert len(x['rows'])==20 and x['model_rollout_candidates_per_plan']==8 and x['model_rollout_blocks_per_plan']==5 and x['model_replans']==4 and x['diagnostic_predictions']==20
 for j in range(4):
  z=x['rows'][5*j];scores=np.array(z['candidate_scores']);chosen=z['chosen_candidate'];assert scores.shape==(8,) and np.isfinite(scores).all() and int(scores.argmin())==chosen
  rng=np.random.default_rng(20261225+i*100+j);pr=rng.normal(0,.30,(8,5,2)).clip(-1,1).astype(np.float32);pr[0]=0.;raw=np.repeat(pr[:,:,None,:],5,axis=2).reshape(8,5,10);norm=(raw-mu)/sd
  for k in range(5):assert np.allclose(np.array(x['rows'][5*j+k]['normalized_plan_block']),norm[chosen,k],rtol=0,atol=1e-6)
  assert np.allclose(a[j*25:(j+1)*25],raw[chosen].reshape(25,2),atol=1e-6,rtol=0)
 frames=np.load(f.with_suffix('.npz'))['frames'];assert frames.shape==(6,224,224,3) and frames.dtype==np.uint8
 raw=PushT(resolution=224);env=ood.OODPushTWrapper(raw)
 try:
  env.reset(seed=P['seed'],options={'state':np.array(t['start_state'],float),'goal_state':g});env.configure_ood(**cfg)
  assert x['actual_mass']==raw.block.mass and x['actual_moment']==raw.block.moment
  assert np.array_equal(q[0],raw._get_obs()) and np.array_equal(raw.render(),frames[0])
  for j,u in enumerate(a):
   h=env.ood_hits;env.step(u.astype(np.float32));assert np.array_equal(raw._get_obs(),q[j+1]),(f,j);assert env.ood_hits-h==x['hits'][j] and int(raw.n_contact_points)==x['contacts'][j]
   if (j+1)%25==0:assert np.array_equal(raw.render(),frames[(j+1)//25]),(f,j,'pixels')
  assert np.array_equal(raw._goal,frames[-1])
 finally:env.close()
 row={z:x[z] for z in ['model','case','condition','terminal_joint_position_error_px','terminal_block_center_error_px','terminal_block_angle_error_rad','physical_success_final','physical_success_ever','physical_success_sustained_final10','planning_wall_seconds']}
 row.update(bar_hits=sum(x['hits']),contact_commands=int(np.count_nonzero(x['contacts'])),trace_sha256=sha(f),frame_sha256=sha(f.with_suffix('.npz')),exact_native_replay=True)
 details.append(row);rows[m,c,i]=x;print('PASS replay',m,c,i,flush=True)
metrics=['terminal_joint_position_error_px','terminal_block_center_error_px','terminal_block_angle_error_rad','physical_success_final','physical_success_ever','physical_success_sustained_final10','planning_wall_seconds']
summary={};rng=np.random.default_rng(20261230)
for m in P['model_order']:
 ids=[i for i in P['cases'] if all((m,c,i) in rows for c in P['conditions'])]
 if not ids:continue
 base=[rows[m,'nominal',i] for i in ids];oodrows=[rows[m,'invisible_bar',i] for i in ids]
 pairs=[]
 for x,y in zip(base,oodrows):
  assert np.array_equal(x['states'][0],y['states'][0]) and x['actual_mass']==y['actual_mass'] and x['actual_moment']==y['actual_moment'] and sum(x['hits'])==0
  pairs.append(dict(case=x['case'],bar_hits=sum(y['hits']),paired_states_bit_identical=np.array_equal(x['states'],y['states']),paired_controls_bit_identical=np.array_equal(x['controls'],y['controls']),nominal_success_final=x['physical_success_final'],bar_success_final=y['physical_success_final']))
 boot=rng.integers(0,len(ids),(10000,len(ids)));stat={}
 for k in metrics:
  a=np.array([x[k] for x in base],float);b=np.array([x[k] for x in oodrows],float);d=b-a
  stat[k]={'nominal_mean':float(a.mean()),'bar_mean':float(b.mean()),'bar_minus_nominal':float(d.mean()),'bootstrap_case_95pct':np.quantile(d[boot].mean(axis=1),[.025,.975]).tolist(),'paired_differences':d.tolist()}
 summary[m]={'ids':ids,'paired_cases':len(ids),'bar_contact_positive_cases':sum(x['bar_hits']>0 for x in pairs),'exact_state_pairs':sum(x['paired_states_bit_identical'] for x in pairs),'exact_control_pairs':sum(x['paired_controls_bit_identical'] for x in pairs),'stats':stat,'pairs':pairs}
r={'expected_episodes_per_model':P['expected_episodes_per_model'],'verified_episodes':len(rows),'verified_original_controls':len(rows)*100,'independent_native_replay_controls':len(rows)*100,'summary':summary,'details':details}
(R/'verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(summary,indent=2))
