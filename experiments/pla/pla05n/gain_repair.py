"""Calibrate a scalar response gain on development cases and evaluate it in frozen LeWM latent space. The first 64 native Test pairs were previously inspected; inference uses a single history and repeated-query rollout."""
import pathlib, numpy as np, json, hashlib, sys, argparse
R=pathlib.Path(__file__).resolve().parent
CW=R.parent/'pla05l/previous/WorldEvidence_PLA05IJK/pla05i/upstream'
sys.path.insert(0,str(CW))
from contextworld.benchmarks.reacher_arm_mass_icl_score import reacher_arm_mass_prediction_metrics
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fit():
 d=np.load(R/'development_predictions.npz')
 baseline=d['repeated_query'];assert np.array_equal(baseline[:,0],baseline[:,1])
 p=d['matched']-baseline;dp=p[:,1]-p[:,0];dt=d['targets'][:,1]-d['targets'][:,0]
 gain=float(np.sum(dp.astype(np.float64)*dt)/np.sum(dp.astype(np.float64)**2))
 meta={'gain':gain,'formula':'g = sum((delta native response)*(delta target)) / sum(delta native response^2); corrected = repeated query + g*(native forecast - repeated query)','fit_split':'ContextWorld publisher Development, hash-preselected first 64 pair IDs','dev_pairs':len(d['ids']),'fit_predictions_sha256':sha(R/'development_predictions.npz'),'fit_ids':d['ids'].tolist(),'code_sha256':sha(R/'gain_repair.py'),'native_checkpoint_sha256':json.loads((R/'development_results.json').read_text())['weights_sha256'],'chronology':'First 64 Test baseline outputs viewed before calibration; full Test predictor execution launched before Dev gain freeze; gain uses no Test outcome or prediction. Previously viewed 64 reported separately; remaining 192 labeled held-out native outcome analysis, not fully prospective registered experiment.'}
 (R/'gain_freeze.json').write_text(json.dumps(meta,indent=2));print('frozen development gain',gain,flush=True)
def metric(ids,p,t):
 z,_=reacher_arm_mass_prediction_metrics(pair_ids=tuple(ids),predicted_lighter=p[:,0],predicted_heavier=p[:,1],target_lighter=t[:,0],target_heavier=t[:,1])
 z['native_endpoint_mse']=float(np.mean((p-t)**2));return z
def evaluate():
 d=np.load(R/'test_predictions.npz');meta=json.loads((R/'gain_freeze.json').read_text());assert sha(R/'development_predictions.npz')==meta['fit_predictions_sha256']
 gain=meta['gain'];baseline=d['repeated_query'];assert np.array_equal(baseline[:,0],baseline[:,1]);corrected=baseline+gain*(d['matched']-baseline)
 assert len(d['ids'])==256
 assert not set(d['ids'])&set(meta['fit_ids'])
 early=np.load(R/'test64_predictions.npz');assert np.array_equal(d['ids'][:64],early['ids'])
 r={}
 for name,sl in [('exploratory64',slice(0,64)),('remaining192',slice(64,None)),('all256',slice(None))]:
  ids=d['ids'][sl].tolist();t=d['targets'][sl]
  r[name]={'pairs':len(ids),'native':metric(ids,d['matched'][sl],t),'corrected':metric(ids,corrected[sl],t)}
  # Paired bootstrap of native vs repaired future discrimination and mean endpoint.
  def scores(p):
   a=((p[:,0]-t[:,0])**2).mean(-1)<((p[:,0]-t[:,1])**2).mean(-1);b=((p[:,1]-t[:,1])**2).mean(-1)<((p[:,1]-t[:,0])**2).mean(-1)
   return (a.astype(float)+b.astype(float))/2
  diff=scores(corrected[sl])-scores(d['matched'][sl])
  mse_diff=np.mean((corrected[sl]-t)**2,axis=(1,2))-np.mean((d['matched'][sl]-t)**2,axis=(1,2))
  rng=np.random.default_rng(20261225);ind=rng.integers(0,len(ids),(10000,len(ids)))
  r[name]['acc_difference_pp_ci95']=np.quantile(diff[ind].mean(1)*100,[.025,.975]).tolist()
  r[name]['native_endpoint_mse_difference_ci95']=np.quantile(mse_diff[ind].mean(1),[.025,.975]).tolist()
 j={'gain':gain,'gain_freeze_sha256':sha(R/'gain_freeze.json'),'test_predictions_sha256':sha(R/'test_predictions.npz'),'scores':r}
 (R/'gain_repair_results.json').write_text(json.dumps(j,indent=2));np.savez_compressed(R/'gain_repair_predictions.npz',ids=d['ids'],native=d['matched'],corrected=corrected,target=d['targets'])
 for k,v in r.items():
  print(k,v['pairs'], {s:{'acc':x['correct_future_rate'],'history':x['correct_history_rate'],'NRE':x['latent_response']['normalized_response_error'],'mse':x['native_endpoint_mse']} for s,x in v.items() if s in ['native','corrected']},'CI',v['acc_difference_pp_ci95'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['fit','evaluate']);a=p.parse_args();fit() if a.stage=='fit' else evaluate()
