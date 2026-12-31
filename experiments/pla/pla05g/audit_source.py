import pathlib, json, numpy as np, itertools, hashlib, importlib.util, collections
R=pathlib.Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('cf',R/'source/dataset.py');cf=importlib.util.module_from_spec(sp);sp.loader.exec_module(cf)
ds=cf.Dataset(R/'source'); selection=json.loads((R/'selection.json').read_text())
results=[]; declarations=[]
for group in selection:
 ctx=group['context']; data=[]
 for r in [ctx,*group['samples']]:
  b=(R/'data'/r['path']).read_bytes(); assert hashlib.sha256(b).hexdigest()==r['sha256']
  d=cf.validate_npz(b,context='sample_id' not in r); declarations.append({'path':r['path'],**d})
  if 'sample_id' in r:
   with np.load(R/'data'/r['path'],allow_pickle=False) as f: data.append((r,{k:f[k] for k in f.files}))
 assert len({declarations[-i]['boundary_sha256'] for i in (1,2,3)})==1
 for (a,x),(b,y) in itertools.combinations(data,2):
  matches=np.all(x['future_actions']==y['future_actions'],axis=1)
  n=int(np.flatnonzero(~matches)[0]) if not matches.all() else len(matches)
  state_max=float(np.max(np.abs(x['observation.state'][:n+1]-y['observation.state'][:n+1])))
  pmax=float(np.linalg.norm(x['observation.state'][:n+1,:3]-y['observation.state'][:n+1,:3],axis=1).max())
  images={k: int(np.count_nonzero(x[k][:n+1]!=y[k][:n+1])) for k in cf.VIEWS}
  results.append({'context':ctx['context_id'],'parent':ctx['parent_id'],'task':ctx['task_id'],'a':a['sample_id'],'b':b['sample_id'],'equal_action_prefix':n,'state_max_abs':state_max,'eef_pos_difference_m':pmax,'rgb_differing_values':images})
R.joinpath('results/source_audit.json').write_text(json.dumps({'members':declarations,'pairs':results},indent=2))
positive=[r for r in results if r['equal_action_prefix']>0]
print('Verified members',len(declarations),'pairs',len(results),'nonempty equal-prefix pairs',len(positive))
print('nonempty prefix exact pose matches',sum(r['state_max_abs']==0 for r in positive),'nonempty prefix exact video matches',sum(sum(r['rgb_differing_values'].values())==0 for r in positive))
print('prefix lengths',collections.Counter(r['equal_action_prefix'] for r in results))
print('max prefix state discrepancy',max((r['state_max_abs'] for r in positive),default=0))
