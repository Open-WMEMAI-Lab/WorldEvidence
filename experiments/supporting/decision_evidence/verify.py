"""Recompute metrics independently from saved physics arrays."""
import json,itertools,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
H=Path(__file__).resolve().parent
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
P=json.loads((H/'decision_protocol.json').read_text());R=json.loads((H/'results.json').read_text())
assert R['status']=='complete' and R['protocol_sha256']==digest(H/'decision_protocol.json')
assert len(P['seeds'])==R['contexts']==32
expected=set(P['seeds']);assert {int(p.stem) for p in (H/'data').glob('*.npz')}==expected=={int(p.stem) for p in (H/'metrics').glob('*.npz')}
checks=3
rows=list(csv.DictReader((H/'context_metrics.csv').open()))
for seed in P['seeds']:
 with np.load(H/'data'/f'{seed}.npz',allow_pickle=False) as d,np.load(H/'metrics'/f'{seed}.npz',allow_pickle=False) as m:
  assert str(m['source_sha256'])==digest(H/'data'/f'{seed}.npz')
  assert sorted(map(tuple,d['support_action'][0]))==sorted(map(tuple,d['support_action'][1]))
  assert np.array_equal(d['factors'],d['physics_receipts'])
  assert len(np.unique(d['factors'],axis=0))==8
  checks+=4
  s=d['support_qpos'];q=d['query_qpos'];xy=q[:,:,-1,2:4]
  np.testing.assert_array_equal(m['query_xy'],xy)
  obs=[s[:,0,0,2:5],s[:,0,[0,-1],2:5],s[:,0,::10,2:5],s[:,:,::10,2:5],s[:,:,::10,:5]]
  for mi,o in enumerate(obs):
   for k,(i,j) in enumerate(itertools.combinations(range(8),2)):
    np.testing.assert_allclose(m['dist'][mi,k],np.max(np.abs(o[i]-o[j])),rtol=0,atol=1e-12);checks+=1
  for i in [1,3,6]:
   g=(seed+i)%32; j=(i+1)%8; pi=list(itertools.combinations(range(8),2)).index(tuple(sorted([i,j])));l0=np.linalg.norm(xy[i]-xy.reshape(32,2)[g],axis=-1);l1=np.linalg.norm(xy[j]-xy.reshape(32,2)[g],axis=-1);u=l0-l0.min();v=l1-l1.min()
   out=linprog([0,0,0,0,1],A_ub=[[*u,-1],[*v,-1]],b_ub=[0,0],A_eq=[[1,1,1,1,0]],b_eq=[1],bounds=[(0,1)]*4+[(0,None)],method='highs')
   assert out.success and np.isclose(out.fun,m['mixed'][pi,g],atol=1e-8);checks+=1
  for r in [x for x in rows if int(x['seed'])==seed]:
   mi=['reset','first_endpoint','first_trajectory','both_trajectories','both_with_pusher'].index(r['mode']);mask=m['dist'][mi]<=2*float(r['eps_m'])+1e-12
   assert int(r['ambiguous_pairs'])==mask.sum()
   assert int(r['decision_ambiguous_pairs'])==np.sum(mask&(m['mixed'].max(1)>1e-9))
   np.testing.assert_allclose(float(r['worst_pair_goal_mixed_regret_m']),np.max(mask[:,None]*m['mixed']),atol=1e-12)
   checks+=3
print(json.dumps({'independent_checks_passed':checks,'contexts':len(expected),'verification':'raw saved arrays; extra LP comparisons and metric recomputation'},indent=2))
