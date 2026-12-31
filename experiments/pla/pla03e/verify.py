"""Check array consistency, lineage and balance; independently recompute primary metrics."""
from analyze import *
from collections import Counter
def verify():
 roots=[HERE,HERE/'calibration_extension',HERE/'mujoco_physics'];checks=[]
 def check(name,condition):
  if not condition:raise AssertionError(name)
  checks.append(name)
 for root in roots:
  check(str(root.name)+' protocol hash',digest(root/'protocol.json')==(root/'protocol_frozen.sha256').read_text().split()[0])
 seen=set();nrows=[];balance=Counter();native_arms=updates=0
 results=json.loads((HERE/'results/analysis.json').read_text())
 for root in roots[:2]:
  p=json.loads((root/'protocol.json').read_text())
  expected={s for split in ['development','calibration','test'] for s in p[split+'_seeds']}
  check(root.name+' exact coverage',set(int(x.stem) for x in (root/'data').glob('*.npz'))==expected==set(int(x.stem) for x in (root/'native').glob('*.npz')))
  check(root.name+' disjoint',not expected&seen);seen|=expected
  for f in (root/'native').glob('identity*.json'):
   v=json.loads(f.read_text());check(f.name+' identity',v['checkpoint_sha256']==P['checkpoint_sha256'] and v['commit']==P['commit'] and v['protocol_sha256']==digest(root/'protocol.json'))
  for s in sorted(expected):
   d=read(root/'data',s);n=read(root/'native',s)
   check(f'{s} linkage',int(d['seed'])==s and str(n['data_sha256'])==digest(root/'data'/f'{s}.npz'))
   check(f'{s} dimensions',d['support_state'].shape==(4,4,2,21,7) and d['query_state'].shape==(4,4,21,7) and n['actual_visual'].shape==(4,4,5,384))
   for k in ('state','visual','proprio'):
    q=d['query_'+k][:,:,0];a=d['support_'+k][:,:,:,0]
    check(f'{s} {k} identical reset',np.array_equal(q,np.broadcast_to(q[0,0],q.shape)) and np.array_equal(a,np.broadcast_to(a[:,0:1,0:1],a.shape)))
   for a in d['support_action']:
    check(f'{s} physical order swap',not np.array_equal(a[0],a[1]) and sorted(map(tuple,a[0]))==sorted(map(tuple,a[1])))
   r=d['regime'];check(f'{s} factor receipts',np.allclose(d['support_physics'][...,-2:],np.broadcast_to(r[:,::-1][None,:,None,:],(4,4,2,2))) and np.allclose(d['query_physics'][...,-2:],np.broadcast_to(r[:,::-1][:,None,:],(4,4,2))))
   check(f'{s} fixed mass inertia',np.all(d['support_physics'][...,:2]==d['support_physics'][0,0,0,:2]))
   seq=d['phase_regime'];check(f'{s} switch schedule',seq[0]==seq[3] and set([int(seq[0]^seq[1]),int(seq[1]^seq[2])])=={1,2})
   if s not in P['test_seeds']:continue
   balance[(str(d['shape']),tuple(seq))]+=1
   f=n['predicted_visual'];t=n['actual_visual']
   check(f'{s} native dimensions/finiteness',f.shape==(4,7,4,5,384) and np.isfinite(f).all() and np.isfinite(t).all())
   check(f'{s} carry and reset',np.allclose(f[0,0],n['frozen_visual'],rtol=1e-6,atol=1e-6) and np.allclose(f[1:,0],f[:-1,1],rtol=1e-6,atol=1e-6) and np.allclose(f[0,1],f[0,5],atol=1e-6,rtol=1e-6) and np.allclose(f[0,1],f[0,6],atol=1e-6,rtol=1e-6))
   count=np.array([[0,1,1,1,1,1,p+1] for p in range(4)])
   check(f'{s} gradient budgets and actual parameter updates',np.array_equal(n['update_counts'],count) and np.all(n['update_delta_sq'][:,1:]>0) and np.all(n['update_delta_sq'][:,0]==0))
   native_arms+=28;updates+=int(count.sum())
   ds=[]
   for p,r0 in enumerate(seq):
    err=[]
    for arm in [1,2]:
     pair=[]
     for i,j in itertools.combinations(range(4),2):
      v=f[p,arm,i,-1].astype(float)-f[p,arm,j,-1].astype(float)
      w=t[r0,i,-1].astype(float)-t[r0,j,-1].astype(float)
      pair.append(np.sum((v-w)**2)/384)
     err.append(np.mean(pair))
    ds.append(err[1]-err[0])
   nrows.append(float(np.mean(ds)))
 check('balanced 8 schedules each shape',len(balance)==16 and set(balance.values())=={1})
 orig=results['summary']['latent_action_effect_swapped_actions_minus_matched']['context_values']
 check('primary independent calculation matches',np.allclose(nrows,orig,atol=1e-7,rtol=1e-5))
 check('native coverage and gradient total',native_arms==448 and updates==480 and results['coverage']['test_completed']==16 and results['coverage']['test_missing']==[])
 m=roots[2];p=json.loads((m/'protocol.json').read_text());expected=set(p['development_seeds']+p['test_seeds']);check('independent simulator seeds',not seen&expected and set(int(x.stem) for x in (m/'data').glob('*.npz'))==expected)
 qual=json.loads((m/'qualification.json').read_text())
 for row in qual['rows']:
  d=read(m/'data',row['seed']);q=d['query_qpos'][:,:,-1,2:4];check(f"MuJoCo {row['seed']} parameter receipt",np.allclose(d['factors'],d['physics_receipts']))
  for name,bit in [('mass',4),('friction',2),('damping',1)]:
   value=np.mean([np.linalg.norm(q[r]-q[r^bit],axis=-1).mean() for r in range(8) if not r&bit]);check(f"MuJoCo {row['seed']} {name} independent recomputation",np.isclose(value,row[name+'_endpoint_shift_m']))
 check('MuJoCo qualification coverage',qual['n']==16 and qual['physical_test_trajectories']==768)
 v=json.loads((HERE/'results/balanced_probe_sensitivity.json').read_text());check('balanced supplemental calibration disjoint',v['n_calibration']==16 and len(set(v['calibration_seeds']))==16 and not set(v['calibration_seeds'])&set(P['test_seeds']))
 out={'checks_passed':len(checks),'checks':checks,'main_test_contexts':16,'native_arms':native_arms,'gradient_updates':updates,'independently_recomputed_primary':float(np.mean(nrows)),'scope':'Consistency audit of saved data and metrics, not independent re-training or external validation.'}
 (HERE/'results/verification.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='checks'})
if __name__=='__main__':verify()
