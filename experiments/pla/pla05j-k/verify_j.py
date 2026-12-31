import json,hashlib,pathlib,sys,numpy as np
R=pathlib.Path(__file__).resolve().parent;U=R.parent/'pla05i';sys.path.insert(0,str(U/'upstream'))
from contextworld.benchmarks.contact_friction_icl_score import contact_friction_prediction_metrics
checks=[];counts=0
for f in ['source_fragments.json','fresh_source_fragments.json','residual_source_fragment.json']:
 for x in json.loads((R/'results'/f).read_text()):
  p=U/'data'/x['path']; assert p.stat().st_size==x['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'];checks.append(x['path'])
fresh=json.loads((R/'results/fresh_confirmation.json').read_text())
for task in ['contact_friction','action_strength','motion_damping']:
 out=R/'results'/task;assert hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest()==(out/'freeze.sha256').read_text()
 reports=json.loads((out/'evaluation.json').read_text())
 for stage in ['confirmation','test','fresh']:
    d=np.load(out/(stage+'_predictions.npz'),allow_pickle=False);reported=fresh[task]['metrics'] if stage=='fresh' else reports[stage]['metrics']
    for meth,rr in reported.items():
        a=d[meth];b=d['target'];m,_=contact_friction_prediction_metrics(pair_ids=tuple(d['ids'].tolist()),predicted_low=a[:,0],predicted_high=a[:,1],target_low=b[:,0],target_high=b[:,1]);assert np.isclose(m['correct_future_rate'],rr['accuracy'],atol=1e-12) and np.isclose(m['correct_history_rate'],rr['history_win'],atol=1e-12) and np.isclose(m['latent_response']['normalized_response_error'],rr['nre'],atol=1e-12)
        assert np.isclose(np.square(a-b).sum()/np.square(d['current']-b).sum(),rr['endpoint_ratio'],atol=1e-12);counts+=1
 if task=='motion_damping':
    assert hashlib.sha256((out/'residual_weights.npz').read_bytes()).hexdigest()==(out/'residual_freeze.sha256').read_text()
    d=np.load(out/'residual_confirmation.npz');rr=json.loads((out/'residual_confirmation.json').read_text())['metrics']
    for meth,v in rr.items():
     a=d[meth];b=d['target'];m,_=contact_friction_prediction_metrics(pair_ids=tuple(d['ids'].tolist()),predicted_low=a[:,0],predicted_high=a[:,1],target_low=b[:,0],target_high=b[:,1]);assert np.isclose(m['correct_future_rate'],v['accuracy']) and np.isclose(m['correct_history_rate'],v['history_win']) and np.isclose(m['latent_response']['normalized_response_error'],v['nre']);counts+=1
checks_native={}
for stage in ['closed_loop','menu']:
 p=R/'results'/(stage+'.npz')
 if not p.exists():continue
 d=np.load(p);j=json.loads((R/'results'/(stage+'.json')).read_text());x=np.linalg.norm(d['trajectory_xy']-d['goals_xy'][:,None,None],axis=-1)*1000
 assert np.array_equal(x,d['distances_mm'])
 for i,(name,v) in enumerate(j['methods'].items()):
    assert np.isclose(v['mean_terminal_mm'],x[:,i,-1].mean(),atol=1e-12);assert np.isclose(v['success_10mm'],(x[:,i,-1]<=10).mean(),atol=1e-12)
 checks_native[stage]={'contexts':len(x),'metrics_match':True,'data_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
out={'original_training_fragments_verified':len(set(checks)),'publisher_scorer_metrics_recomputed':counts,'native_results':checks_native}
(R/'results/verification.json').write_text(json.dumps(out,indent=2));print(out)
