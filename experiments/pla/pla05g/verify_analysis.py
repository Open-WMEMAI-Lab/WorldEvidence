import itertools,json,hashlib,pathlib, numpy as np, collections
R=pathlib.Path(__file__).resolve().parent
sel=json.loads((R/'selection.json').read_text());rows=[(g['context'],r) for g in sel for r in g['samples']]
summary={};checks=0
assert len(sel)==30 and len(rows)==90
ids={r['sample_id'] for c,r in rows}
assert len(ids)==90
for kind in ['replay','replay_refresh']:
 d=R/'results'/kind
 assert {int(p.stem) for p in d.glob('*.npz')}==ids
 assert {int(p.stem) for p in d.glob('*.json')}==ids
 data=[]
 for c,r in rows:
  sid=r['sample_id']; result=json.loads((d/f'{sid:05d}.json').read_text())
  with np.load(d/f'{sid:05d}.npz',allow_pickle=False) as f,np.load(R/'data'/r['path'],allow_pickle=False) as src,np.load(R/'data'/c['path'],allow_pickle=False) as ctx:
   q=f['q'];ref=f['reference'];g=f['goal'];s=f['sim_state'];a=f['actions']
   assert np.array_equal(ref,src['observation.state']) and np.array_equal(a,src['future_actions']);checks+=2
   assert np.array_equal(s[0],ctx['simulator_state']);checks+=1
   assert len(g)==len(q)==len(s)==129 and g.dtype==bool and q.shape==(129,8)
   assert np.isfinite(q).all() and np.isfinite(s).all();checks+=2
   absolute=np.abs(q-ref)
   assert np.allclose(absolute.max(0),result['max_abs'],rtol=0,atol=0)
   assert np.allclose(np.sqrt((absolute**2).mean(0)),result['rmse'],rtol=0,atol=0);checks+=2
   assert result['qualified']==bool(absolute.max()<=.001)
   success=g.all(1)
   assert result['ever']==bool(success.any()) and result['final']==bool(success[-1]);checks+=3
   data.append({'sample':sid,'context':c['context_id'],'task':c['task_id'],'parent':c['parent_id'],'qualified':result['qualified'],'position_max_mm':float(1000*np.linalg.norm(q[:,:3]-ref[:,:3],axis=-1).max()),'position_rmse_mm':float(1000*np.sqrt(np.mean(np.sum((q[:,:3]-ref[:,:3])**2,axis=1)))),'qualified_position_1mm':bool(np.linalg.norm(q[:,:3]-ref[:,:3],axis=-1).max()<=.001),'ever':bool(success.any()),'final':bool(success[-1]),'lost_initial_goal':bool((g[0]&~g[-1]).any()),'ever_lost_achieved_predicate':bool((np.maximum.accumulate(g,axis=0)&~g).any()),'first_success':int(np.argmax(success)) if success.any() else -1,'initial_success':bool(success[0]),'end_predicates':g[-1].tolist(),'initial_predicates':g[0].tolist()})
 summary[kind]={'records':data,'qualified':sum(x['qualified'] for x in data),'qualified_position_1mm':sum(x['qualified_position_1mm'] for x in data),'ever':sum(x['ever'] for x in data),'final':sum(x['final'] for x in data),'initial_success':sum(x['initial_success'] for x in data),'lost_initial_goal':sum(x['lost_initial_goal'] for x in data),'ever_lost_achieved_predicate':sum(x['ever_lost_achieved_predicate'] for x in data),'position_max_mm_mean':float(np.mean([x['position_max_mm'] for x in data])),'position_rmse_mm_mean':float(np.mean([x['position_rmse_mm'] for x in data]))}
x=summary['replay']['records'];y=summary['replay_refresh']['records'];assert len(x)==len(y)
pairs=[]
for a,b in zip(x,y):
 assert a['sample']==b['sample']
 pairs.append({'sample':a['sample'],'context':a['context'],'delta_max_mm':a['position_max_mm']-b['position_max_mm'],'changed_final_success':a['final']!=b['final'],'changed_final_predicates':a['end_predicates']!=b['end_predicates']})
pids=sorted({p['context'] for p in pairs});ctx=np.array([np.mean([p['delta_max_mm'] for p in pairs if p['context']==i]) for i in pids])
rng=np.random.default_rng(82716);ci=np.quantile(ctx[rng.integers(0,len(ctx),(10000,len(ctx)))].mean(1),[.025,.975])
summary['paired']={'pairs':pairs,'mean_max_position_error_reduction_mm':float(ctx.mean()),'context_bootstrap_95_interval_mm':ci.tolist(),'changed_final_success':sum(x['changed_final_success'] for x in pairs),'changed_final_predicates':sum(x['changed_final_predicates'] for x in pairs)}
s=json.loads((R/'results/source_audit.json').read_text());assert len(s['members'])==120 and len(s['pairs'])==90;checks+=2
# independently verify learning predictions' metric computations and source array correspondence.
with np.load(R/'results/learning/data_and_predictions.npz',allow_pickle=False) as f:
 q=f['q'];source=q[:,1:,:3];metrics=json.loads((R/'results/learning/metrics.json').read_text())
 assert np.array_equal(f['sample'],np.array([r['sample_id'] for c,r in rows]))
 for met in metrics:
  pred=f[met['model']];h=met['horizon'];mask=f[met['split']]
  got=np.linalg.norm(pred[:,h-1]-source[:,h-1],axis=-1)[mask].mean()
  np.testing.assert_allclose(got,met['mae_m'],rtol=1e-6,atol=1e-9)
  costs=[]
  for i in np.flatnonzero(mask)[::3]:
   actual=source[i:i+3,h-1];predicted=pred[i:i+3,h-1]
   choose=np.argmin(np.linalg.norm(predicted[:,None]-actual[None],axis=-1),axis=0)
   costs.append(np.linalg.norm(actual[choose]-actual,axis=-1).mean())
  np.testing.assert_allclose(costs,met['context_regret_m'],rtol=1e-6,atol=1e-9);checks+=2
summary['computational_checks']=checks
(R/'results/summary.json').write_text(json.dumps(summary,indent=2))
for kind in ['replay','replay_refresh','paired']:
 print(kind,{k:v for k,v in summary[kind].items() if k not in ('records','pairs')})
print('checks',checks)
