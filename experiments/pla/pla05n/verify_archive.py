"""Independent NumPy score check of the archived native arrays and gain correction."""
from pathlib import Path
import hashlib,json,numpy as np
R=Path(__file__).parent
def verify(d,j):
 t=d['targets'].astype(np.float64)
 for k,m in j['results'].items():
  p=d[k].astype(np.float64)
  low=np.mean((p[:,0]-t[:,0])**2,-1);high=np.mean((p[:,1]-t[:,1])**2,-1)
  c=np.mean((p[:,0]-t[:,1])**2,-1);b=np.mean((p[:,1]-t[:,0])**2,-1)
  acc=np.mean(np.r_[low<c,high<b]);h=np.mean(np.r_[low<b,high<c]);dp=p[:,1]-p[:,0];dt=t[:,1]-t[:,0]
  nre=np.sum((dp-dt)**2)/np.sum(dt**2)
  assert acc==m['correct_future_rate'] and h==m['correct_history_rate'] and abs(nre-m['latent_response']['normalized_response_error'])<1e-10
dev=np.load(R/'development_predictions.npz');t64=np.load(R/'test64_predictions.npz');te=np.load(R/'test_predictions.npz')
for d,name in [(dev,'development'),(t64,'test64'),(te,'test')]:verify(d,json.loads((R/f'{name}_results.json').read_text()))
assert len(te['ids'])==256 and len(set(te['ids']))==256 and len(dev['ids'])==64 and not set(te['ids'])&set(dev['ids'])
for k in te.files:assert np.array_equal(te[k][:64],t64[k])
gain=json.loads((R/'gain_freeze.json').read_text())['gain'];dp=(dev['matched']-dev['repeated_query']).astype(np.float64);dp=dp[:,1]-dp[:,0];dt=dev['targets'][:,1]-dev['targets'][:,0]
assert abs(gain-np.sum(dp*dt)/np.sum(dp**2))<1e-5
z=np.load(R/'gain_repair_predictions.npz');assert np.array_equal(z['corrected'],te['repeated_query']+gain*(te['matched']-te['repeated_query']))
out={'source_prediction_records_verified':9,'exact_first64_preserved':True,'dev_test_id_disjoint':True,'correction_exact_array_recomputed':True,'gain':gain}
(R/'archive_verification.json').write_text(json.dumps(out,indent=2));print(out)
