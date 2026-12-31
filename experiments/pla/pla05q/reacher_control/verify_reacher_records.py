import hashlib,json,pathlib,numpy as np
R=pathlib.Path(__file__).parent
suite=json.loads((R/'data/reacher_2b_ood_invisible_arc.json').read_text())
meta=json.loads((R/'suite_tree.json').read_text())
for f in (R/'data').glob('reacher_*.json'):
 b=f.read_bytes();h=hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest();m=[r for r in meta if r['path'].endswith('/'+f.name)][0];assert m['oid']==h
d=np.load(R/'state_detour_trajectories.npz')
assert d['states'].shape==(50,2,121,2) and d['actions'].shape==(50,2,120,2)
assert np.array_equal(d['states'][:,0,0],np.array([t['start_qpos'] for t in suite['tasks']])) and np.array_equal(d['states'][:,1,0],d['states'][:,0,0])
qg=np.array([t['goal_qpos'] for t in suite['tasks']])
err=np.linalg.norm((d['states']-qg[:,None,None]+np.pi)%(2*np.pi)-np.pi,axis=-1)
s=json.loads((R/'state_detour_summary.json').read_text())
for j,method in enumerate(('direct','stall_reverse')):
 a=s['methods'][method];assert np.isclose(err[:,j,-1].mean(),a['final_qpos_error_rad']);assert np.isclose(err[:,j].min(1).mean(),a['min_qpos_error_rad'])
 assert int(sum(err[:,j,-1]<=.15))==a['final_success_count'] and int(sum(err[:,j].min(1)<=.15))==a['ever_success_count']
rows=json.loads((R/'audit_rows.json').read_text());assert len(rows)==3000
hits=[r for r in rows if r['hit']];none=[r for r in rows if not r['hit']];audit=json.loads((R/'audit_results.json').read_text())
assert len(hits)==audit['hits'] and all(r['obs_error']>1e-6 for r in hits) and all(r['obs_error']<=1e-6 for r in none)
assert all(r['corrected_obs_error']==0 and r['corrected_info_qpos_error']==0 for r in rows)
print('PASS all three source Reacher JSONs against published Git blob hashes; 50 source start states, 2x120-step trajectories, terminal/minimum and success metrics; 3,000 observation audit records.')
