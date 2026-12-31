"""Independent numerical verification of source-branch and score records."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.stats import spearmanr
R=Path(__file__).resolve().parent
wr=lambda x:(x+np.pi)%(2*np.pi)-np.pi
source=json.loads((R.parent/'preplay_reacher/data/reacher_2c_ood_2x_damping.json').read_text())
d=np.load(R/'branches.npz')
assert d['ids'].tolist()==list(range(8,20))
assert d['bank'].shape==(12,25,5,5,2)
assert d['qpaths'].shape==(12,25,6,2)
assert np.max(np.abs(d['bank']))<=1.
assert np.array_equal(d['terminal'],d['qpaths'][:,:,-1])
for i,idx in enumerate(d['ids']):
 goal=np.array(source['tasks'][idx]['goal_qpos'])
 assert np.allclose(np.linalg.norm(wr(d['terminal'][i]-goal),axis=-1),d['errors'][i],rtol=0,atol=1e-12)
 assert np.array_equal(d['qpaths'][i,:,0],np.repeat(d['qpaths'][i,0,0][None],25,axis=0))
receipt={'physical_source_branches':300,'actual_control_calls_including_replayed_probes':10500,'candidate_actions_per_branch':25,'models':{}}
for model in ('GAWM','LeWM'):
 p=R/f'{model}_case_results.json'
 if not p.exists():continue
 rows=json.loads(p.read_text());scores=np.load(R/f'{model}_candidate_scores.npy')
 assert len(rows)==24 and scores.shape==(24,25)
 for r,sc in zip(rows,scores):
  i=r['task']-8;a=d['errors'][i];chosen=int(np.argmin(sc));best=int(np.argmin(a))
  assert r['chosen']==chosen and r['best']==best
  assert abs(r['terminal_error_rad']-a[chosen])<1e-12
  assert abs(r['regret_rad']-(a[chosen]-a[best]))<1e-12
  assert bool(r['success'])==bool(a[chosen]<=.15)
  assert abs(r['rho']-spearmanr(sc,a).statistic)<1e-12
 summary=json.loads((R/f'{model}_summary.json').read_text())[model]
 for method in ('native','gain'):
  subset=[r for r in rows if r['method']==method]
  for key in ('terminal_error_rad','regret_rad','rho','oracle_error_rad'):
   assert abs(np.mean([r[key] for r in subset])-summary[method][key])<1e-12
 receipt['models'][model]={'case_rows_verified':len(rows),'candidate_scores_verified':scores.size,'checkpoint_frozen':(R/f'{model}_frozen_state_hash.txt').read_text().strip()}
(R/'verification.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2))
