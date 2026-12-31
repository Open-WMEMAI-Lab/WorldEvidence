import pathlib,json,numpy as np
R=pathlib.Path(__file__).resolve().parent
q=[]
for p in sorted((R/'durability_results').glob('*.json')):
 d=json.loads(p.read_text());f=np.load(p.with_suffix('.npz'));ref=np.load(R/'results'/p.with_suffix('.npz').name)
 t=f['trace'];a=f['actions'];k=len(ref['actions'])
 assert np.array_equal(a[:k],ref['actions']) and d['first_success']==d['primary_first_hit']
 # At final row continuation has actual gripper state recorded.
 assert np.isclose(t[-1,9],d['gripper_driver_normalized']) and np.isclose(t[-1,8],d['gripper_contact'])
 assert len(a)==(d['first_success']+20 if d['has_first_hit'] else 200)
 q.append(d)
assert len(q)==30
report={}
for name,mode,wall in [('clean_direct','direct',False),('wall_direct','direct',True),('wall_detour','detour',True)]:
 a=[d for d in q if d['mode']==mode and d['wall']==wall]
 hit=[d for d in a if d['has_first_hit']]
 report[name]={'n':len(a),'first_hit':len(hit),'inside_after20':sum(d['inside_after20'] for d in a),'released_stable_after20':sum(d['released_stable_after20'] for d in a),'exact_primary_action_prefix':sum(d['max_action_prefix_difference']==0 for d in a),'exact_primary_first_hit':sum(d['first_success']==d['primary_first_hit'] for d in a),'successful_final_distance_mm':[(d['case'],1000*d['terminal_distance']) for d in hit]}
(R/'durability_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
