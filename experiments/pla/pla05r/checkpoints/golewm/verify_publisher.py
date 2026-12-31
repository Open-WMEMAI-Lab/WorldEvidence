import pathlib,json,numpy as np
from publisher_paired_scorer import paired_latent_response_metrics
R=pathlib.Path(__file__).resolve().parent;O=R/'results';f=np.load(O/'test.npz');s=json.loads((O/'test.json').read_text())['metrics'];ids=f['ids'].tolist();report={}
for name,m in s.items():
 slot=name in ('slot_pred','slot_pred_swapped');t=f['slot_target'] if slot else f['target'];p=f[name]
 p=p.reshape(len(ids),2,-1);t=t.reshape(len(ids),2,-1)
 result,_=paired_latent_response_metrics(pair_ids=ids,predicted_first=p[:,0],predicted_second=p[:,1],target_first=t[:,0],target_second=t[:,1])
 assert np.isclose(result['normalized_response_error'],m['nre'],atol=1e-8,rtol=1e-6)
 report[name]=result
(O/'publisher_metric_verification.json').write_text(json.dumps(report,indent=2))
print('Verified exact publisher scorer on',len(report),'model/condition metrics')
