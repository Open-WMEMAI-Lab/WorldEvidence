"""Independent archive recomputation for exact executed stop-window trajectories."""
import pathlib,json,numpy as np,csv
R=pathlib.Path(__file__).resolve().parent
source=json.loads((R/'suites/ogbcube_2b_ood_invisible_3d_wall.json').read_text())['tasks']
q=[]
for p in sorted((R/'stop_resume_results').glob('*.json')):
 a=json.loads(p.read_text());f=np.load(p.with_suffix('.npz'));tr=f['trace'];acts=f['actions'];old=np.load(R/'results'/f"{a['case']:02d}_detour_wall1.npz")
 prefix=len(acts) if a['mode']=='unfiltered' else 25
 assert np.array_equal(acts[:prefix],old['actions'][:prefix])
 assert np.array_equal(tr[:prefix,:6],old['trace'][:prefix,:6])
 d=np.linalg.norm(tr[:,3:6]-source[a['case']]['goal_cube_pos'],axis=1);hit=np.flatnonzero(d<=.04)
 assert bool(len(hit))==a['success'] and (int(hit[0]) if len(hit) else -1)==a['first_success']
 assert np.isclose(d[-1],a['terminal_distance'],rtol=1e-12,atol=1e-12)
 assert len(acts)<=200 and len(tr)==len(acts)+1
 hold=acts[25:35];s=tr[25:36]
 expected={
  'hold_motion_violation_steps':int(np.any(abs(hold[:,:4])>1e-12,axis=1).sum()),
  'hold_gripper_command_change_steps':int((abs(hold[:,4]-acts[24,4])>1e-12).sum()),
  'hold_intervention_delta':int(s[-1,-1]-s[0,-1])
 }
 for n,k in [('effector',slice(0,3)),('cube',slice(3,6))]:
  xyz=s[:,k];expected[f'hold_{n}_path_mm']=1000*np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()
  expected[f'hold_{n}_net_mm']=1000*np.linalg.norm(xyz[-1]-xyz[0]);expected[f'hold_{n}_max_mm']=1000*np.linalg.norm(xyz-xyz[0],axis=1).max()
 for k,v in expected.items():assert np.isclose(a[k],v,rtol=1e-12,atol=1e-12)
 q.append(a)
assert len(q)==20
g={mode:sorted([x for x in q if x['mode']==mode],key=lambda x:x['case']) for mode in ['unfiltered','hold']}
rng=np.random.default_rng(2026122510);idx=rng.integers(10,size=(10000,10))
keys=['success','terminal_distance','hold_motion_violation_steps','hold_gripper_command_change_steps','hold_effector_path_mm','hold_effector_net_mm','hold_effector_max_mm','hold_cube_path_mm','hold_cube_net_mm','hold_cube_max_mm','hold_intervention_delta']
summary={}
for n,rows in g.items():
 summary[n]={'n':len(rows),'success_count':sum(x['success'] for x in rows),'controller_controls':sum(x['native_controls'] for x in rows),'mean_first_hit_successes':float(np.mean([x['first_success'] for x in rows if x['success']]))}
 for k in keys[1:]:summary[n][k]=float(np.mean([x[k] for x in rows]))
cmp={}
for k in keys:
 d=np.array([float(a[k])-float(b[k]) for a,b in zip(g['hold'],g['unfiltered'])])
 if k=='success':d*=100
 if k=='terminal_distance':d*=1000
 cmp[k]={'hold_minus_unfiltered':float(d.mean()),'paired_bootstrap_95ci':np.quantile(d[idx].mean(1),[.025,.975]).tolist()}
rep={'verified_trajectories':20,'source_case_ids':list(range(0,50,5)),'action_prefix_exact':20,'groups':summary,'comparisons':cmp,'raw_rows':q}
(R/'stop_resume_summary.json').write_text(json.dumps(rep,indent=2))
print(json.dumps({k:v for k,v in rep.items() if k!='raw_rows'},indent=2))
