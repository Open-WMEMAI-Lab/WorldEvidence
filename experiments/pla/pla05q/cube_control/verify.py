"""Independent trace-first-hit, source integrity, matched bootstrap verification."""
import pathlib,json,numpy as np,hashlib,collections,csv
R=pathlib.Path(__file__).resolve().parent
rng=np.random.default_rng(2026122508)
source_tree=json.loads((R/'suite_tree.json').read_text());provenance={}
for p in sorted((R/'suites').glob('*.json')):
 b=p.read_bytes();x=json.loads(b);q=next(v for v in source_tree if v['path']==str(p.relative_to(R)))
 assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==q['oid']
 assert len(x['tasks'])==len({(t['ep_idx'],t['step_idx']) for t in x['tasks']})==50
 provenance[p.name]={'sha256':hashlib.sha256(b).hexdigest(),'publisher_git_blob':q['oid'],'bytes':len(b),'tasks':50}
walltasks=json.loads((R/'suites/ogbcube_2b_ood_invisible_3d_wall.json').read_text())['tasks'];masstasks=json.loads((R/'suites/ogbcube_2c_ood_2p5x_mass.json').read_text())['tasks']
overlap={k:0 for k in ['start_cube_pos','start_eff_pos','goal_cube_pos','goal_eff_pos']}
for t in walltasks:
 c=np.array(t['bar_center']);n=np.array(t['bar_normal']);n=n/np.linalg.norm(n);tan=np.array([-n[1],n[0]])
 for k in overlap:
  p=np.array(t[k]);rad=.02 if 'cube' in k else .025
  overlap[k]+=int(p[2]<t['z_max'] and abs((p[:2]-c)@n)<t['half_thick']+rad and abs((p[:2]-c)@tan)<t['half_len']+rad)
assert not any(overlap.values())
def read(folder,tasks):
 out=[]
 for p in sorted((R/folder).glob('*.json')):
  d=json.loads(p.read_text());j=d['case'];t=tasks[j];f=np.load(p.with_suffix('.npz'));T=f['trace'];A=f['actions']
  assert len(T)==len(A)+1 and len(A)<=200 and A.shape[1]==5 and np.max(abs(A))<=1
  g=np.array(t['goal_cube_pos']);dist=np.linalg.norm(T[:,3:6]-g,axis=1);hit=np.flatnonzero(dist<=.04)
  assert bool(len(hit))==d['success'] and (int(hit[0]) if len(hit) else -1)==d['first_success']
  assert np.isclose(dist[-1],d['terminal_distance'],rtol=1e-12,atol=1e-12)
  assert np.isclose(T[0,:3].dot(T[0,:3]),T[0,:3].dot(T[0,:3])) # finite starting effector
  assert np.isclose(np.linalg.norm(T[0,:3]-t['start_eff_pos']),d['initial_eff_error'],atol=1e-12)
  assert np.isclose(np.linalg.norm(T[0,3:6]-t['start_cube_pos']),d['initial_cube_error'],atol=1e-12)
  assert int(T[-1,-1])==d['hits'] and int(T[-1,-2])==d['detours']
  out.append(d)
 return out
main=read('results',walltasks);abl=read('ablation_results',walltasks);mass=read('mass_results',masstasks)
assert len(main)==150 and len(abl)==50 and len(mass)==150
def sort(x):return sorted(x,key=lambda a:a['case'])
groups={'clean_direct':sort([x for x in main if not x['wall']]),'wall_direct':sort([x for x in main if x['wall'] and x['mode']=='direct']),'wall_detour':sort([x for x in main if x['mode']=='detour']),'wall_drop_plan':sort(abl),'mass1':sort([x for x in mass if x['mass']==1]),'mass2.5':sort([x for x in mass if x['mass']==2.5]),'mass4':sort([x for x in mass if x['mass']==4])}
summary={}
for name,m in groups.items():
 assert len(m)==50 and [x['case'] for x in m]==list(range(50))
 summary[name]={'n':len(m),'success':sum(x['success'] for x in m),'mean_terminal_distance_mm':1000*np.mean([x['terminal_distance'] for x in m]),'mean_wall_interventions':np.mean([x['hits'] for x in m]),'mean_first_hit_steps_successes_only':np.mean([x['first_success'] for x in m if x['success']]),'max_initial_effector_discrepancy_mm':1000*max(x['initial_eff_error'] for x in m),'max_initial_cube_discrepancy_mm':1000*max(x['initial_cube_error'] for x in m)}
 if name.startswith('mass'):summary[name]['actual_native_mass_kg']=m[0]['native_body_mass'];summary[name]['actual_native_inertia']=m[0]['native_body_inertia']
def cmp(L,R):
 a,b=groups[L],groups[R];idx=rng.integers(50,size=(10000,50));d={}
 for key,scale in [('success',100),('terminal_distance',1000),('hits',1)]:
  diff=scale*np.array([float(x[key])-float(y[key]) for x,y in zip(a,b)])
  d[key]={'difference':float(diff.mean()),'paired_bootstrap_95CI':np.quantile(diff[idx].mean(1),[.025,.975]).tolist()}
 d['converted_failures']=sum(x['success'] and not y['success'] for x,y in zip(a,b));d['converted_losses']=sum(not x['success'] and y['success'] for x,y in zip(a,b));return d
rep={'original_payloads':provenance,'source_wall_overlap_checks':overlap,'native_trajectories_verified':len(main)+len(abl)+len(mass),'total_native_controls':sum(len(np.load(p)['actions']) for fold in ['results','ablation_results','mass_results'] for p in (R/fold).glob('*.npz') if not p.stem.endswith('_frames')),'groups':summary,'comparisons':{l+' minus '+r:cmp(l,r) for l,r in [('wall_detour','wall_direct'),('wall_detour','wall_drop_plan'),('mass2.5','mass1'),('mass4','mass1')]}}
(R/'verified_summary.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
allrows=[dict(group=k,**x) for k,v in groups.items() for x in v];keys=sorted(set.union(*[set(x) for x in allrows]))
with (R/'all_case_metrics.csv').open('w') as f:
 w=csv.DictWriter(f,keys);w.writeheader();w.writerows(allrows)
