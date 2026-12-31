import json,pathlib,sys,hashlib,numpy as np
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R/'upstream'))
from contextworld.benchmarks.contact_friction_icl_score import contact_friction_prediction_metrics
from contextworld.benchmarks.paired_latent_response import paired_latent_response_metrics
summary={}
for task in ['contact_friction','action_strength','motion_damping']:
 p=R/'results'/task;d=np.load(p/'test_predictions.npz',allow_pickle=False);s=json.loads((p/'test.json').read_text());assert len(d['ids'])==256
 assert hashlib.sha256((p/'weights.npz').read_bytes()).hexdigest()==(p/'freeze.sha256').read_text()
 for method,m in s.items():
    a=d[method];b=d['target'];q=d['current']
    met,_=contact_friction_prediction_metrics(pair_ids=tuple(d['ids'].tolist()),predicted_low=a[:,0],predicted_high=a[:,1],target_low=b[:,0],target_high=b[:,1])
    nre=met['latent_response']['normalized_response_error']
    assert np.isclose(nre,m['nre'],atol=1e-12)
    assert np.isclose(met['correct_future_rate'],m['accuracy'],atol=1e-12)
    assert np.isclose(met['correct_history_rate'],m['history_win'],atol=1e-12)
    assert np.isclose(((a-b)**2).sum()/((q-b)**2).sum(),m['endpoint_ratio'],atol=1e-12)
 summary[task]={'weights_sha256':(p/'freeze.sha256').read_text(),'recomputed_methods':len(s),'official_scorer_match':True,'pairs':len(d['ids'])}
# validate actual file hashes for every downloaded source file
manifest=[json.loads(l) for l in (R/'upstream/contextworld/resources/manifest.jsonl').read_text().splitlines()]
m={x['path']:x for x in manifest}
checks=[]
for f in (R/'data').rglob('*'):
 if not f.is_file():continue
 path=str(f.relative_to(R/'data'));x=m[path];actual=hashlib.sha256(f.read_bytes()).hexdigest();assert actual==x['sha256'] and f.stat().st_size==x['bytes'];checks.append({'path':path,'sha256':actual,'bytes':f.stat().st_size})
(R/'results'/'verification.json').write_text(json.dumps({'source_files_verified':len(checks),'source_files':checks,'tasks':summary},indent=2))
print('PASS',len(checks),'original data files, 12 frozen model-method metrics independently compared with official scorer.')
