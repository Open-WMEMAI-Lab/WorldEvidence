"""Independent array/receipt audit; exact physics and scoring replay performed by run.py/source_transfer.py."""
import hashlib,json, pathlib, sys
import numpy as np
from scipy.stats import t
P=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
wrap=lambda q:(q+np.pi)%(2*np.pi)-np.pi
MENU=np.array([(x,y) for x in (-1.,0.,1.) for y in (-1.,0.,1.)]+[(-.5,0),(.5,0),(0,-.5),(0,.5)])
PAIRS=np.array([(a,b) for a in MENU for b in MENU])
ARMS=('endpoint','hold_only','joint')
def audit(split):
 source=json.loads((P/'source_damping.json').read_bytes())['tasks'] if split=='source_cases' else None
 r=json.loads((P/split/'receipt.json').read_text()); rows=r['rows']; groups={}
 for row in rows:
  path=P/split/row['file']; assert sha(path)==row['sha256']
  with np.load(path) as a:
   assert a['obs'].shape==(101,6) and a['actions'].shape==(100,2) and a['scores'].shape==(45,169,3)
   assert np.isfinite(a['integration']).all() and np.isfinite(a['scores']).all()
   np.testing.assert_array_equal(a['scores'][:,:,2],.5*(a['scores'][:,:,0]+a['scores'][:,:,1]))
   j=ARMS.index(row['arm']); ix=np.argmin(a['scores'][:,:,j],axis=1); ix[-1]=np.argmin(a['scores'][-1,:,1]); np.testing.assert_array_equal(a['choices'],ix)
   for k,z in enumerate(ix):
    expected=np.repeat(PAIRS[z],2,axis=0)[:4 if k==44 else 2]; np.testing.assert_array_equal(a['actions'][2*k:2*k+len(expected)],expected)
   np.testing.assert_array_equal(a['actions'][-8:],np.zeros((8,2)))
   xy=a['obs'][:,4:]; d=np.linalg.norm(xy,axis=1)
   check={'terminal':float(d[-1]<=.025),'sustained':float(np.all(d[-8:]<=.025)),'prehold':float(d[92]<=.025),'ever':float(np.any(d[1:]<=.025)),'terminal_mm':d[-1]*1000,'prehold_mm':d[92]*1000,'maxhold_mm':d[-8:].max()*1000,'drift_mm':np.linalg.norm(xy[-1]-xy[92])*1000,'query_count':45*169*12}
   if split=='source_cases':
    task=source[row['case']];np.testing.assert_array_equal(a['obs'][0,:2],task['start_qpos']); np.testing.assert_array_equal(a['obs'][0,2:4],task['start_qvel'])
    e=np.linalg.norm(wrap(a['obs'][:,:2]-np.array(task['goal_qpos'])),axis=-1)
    check.update(terminal_joint=float(e[-1]<=.15),sustained_joint=float(np.all(e[-8:]<=.15)),terminal_rad=e[-1],prehold_rad=e[92],maxhold_rad=e[-8:].max(),drift_rad=np.linalg.norm(wrap(a['obs'][-1,:2]-a['obs'][92,:2])))
   else:
    np.testing.assert_array_equal(a['reward'][1:],(d[1:]<=.025).astype(float))
   for k,v in check.items(): np.testing.assert_allclose(v,row[k],rtol=0,atol=1e-10)
   key=(row.get('seed',row.get('case')),row.get('condition','source_damping')); groups.setdefault(key,[]).append(a['obs'][0].copy())
 for a in groups.values():
  assert len(a)==3
  for b in a[1:]:np.testing.assert_array_equal(a[0],b)
 assert len(rows)==r['episodes'] and r['native_controls']==r['independent_replay_controls']==len(rows)*100
 assert r['candidate_prediction_steps']==len(rows)*45*169*12
 print(split,len(rows),'raw files and candidate ranking, initial state matching, metrics, control count and integrity all passed')
 return {'episodes':len(rows),'paired_contexts':len(groups),'native_controls':r['native_controls'],'candidate_prediction_steps':r['candidate_prediction_steps'],'receipt_sha256':sha(P/split/'receipt.json')}
if __name__=='__main__':
 out={k:audit(k) for k in sys.argv[1:]};(P/'independent_array_audit.json').write_text(json.dumps(out,indent=2))

