import pathlib,json,hashlib,sys,numpy as np
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'pla05i/upstream'))
from contextworld.benchmarks.contact_friction_icl_score import contact_friction_prediction_metrics
od=R/'results/ood';zero=json.loads((od/'summary.json').read_text());sup=json.loads((od/'support_summary.json').read_text());count=0
for task in zero:
 p=od/task;fr=json.loads((p/'freeze.json').read_text());assert task not in fr['sources'];assert hashlib.sha256((p/'weights.npz').read_bytes()).hexdigest()==fr['weights_sha256']
 for f,summary in [('predictions.npz',zero[task]['metrics']),('support_predictions.npz',sup[task]['metrics'])]:
  x=np.load(p/f,allow_pickle=False);b=x['target']
  if f.startswith('support'):assert not set(x['ids'])&set(x['support_ids']) and not set(x['hashes'])&set(x['support_hashes'])
  for name,r in summary.items():
   a=x[name];m,_=contact_friction_prediction_metrics(pair_ids=tuple(x['ids'].tolist()),predicted_low=a[:,0],predicted_high=a[:,1],target_low=b[:,0],target_high=b[:,1]);assert np.isclose(m['correct_future_rate'],r['accuracy']) and np.isclose(m['correct_history_rate'],r['history_win']) and np.isclose(m['latent_response']['normalized_response_error'],r['nre']) and np.isclose(np.square(a-b).sum()/np.square(x['current']-b).sum(),r['endpoint_ratio']);count+=1
(od/'verification.json').write_text(json.dumps({'official_metric_checks':count,'support_and_evaluation_exact_id_and_query_hash_disjoint':True,'source_only_target_mechanism_excluded':True},indent=2))
print(count,'OOD and support method-task scores match publisher scorer')
