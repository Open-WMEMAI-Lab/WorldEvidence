"""Compute exploratory contrasts after primary scoring."""
import json,csv,numpy as np
from pathlib import Path
H=Path(__file__).parent
r=json.load(open(H/'native_decision_summary.json'));v={x['method']:x for x in r['results']}
rng=np.random.default_rng(309000);out=[]
for a,b in [('visual_matched_carry','visual_swapped_actions'),('visual_matched_carry','visual_frozen'),('visual_matched_carry','proprio_matched_carry'),('visual_matched_carry','privileged_pusher_only')]:
 x=np.array(v[a]['context_values'])-np.array(v[b]['context_values']);bs=x[rng.integers(0,len(x),(10000,len(x)))].mean(1);out.append(dict(a=a,b=b,mean=float(x.mean()),ci95=np.quantile(bs,[.025,.975]).tolist(),n=len(x)))
rows=list(csv.DictReader(open(H/'native_decision_rows.csv')))
sel={}
for m in ['proprio_frozen','privileged_pusher_only','proprio_matched_carry','visual_matched_carry']:
 sel[m]={(r['seed'],r['phase'],r['goal']):r['chosen'] for r in rows if r['method']==m}
agreement={}
for m in ['proprio_frozen','proprio_matched_carry','visual_matched_carry']:
 a=sel[m];b=sel['privileged_pusher_only'];assert a.keys()==b.keys();agreement[m]=sum(a[k]==b[k] for k in a)/len(a)
result=dict(status='post-scoring exploratory paired contrasts; no formal inference',contrasts=out,pusher_choice_agreement=agreement)
(H/'native_decision_exploratory_contrasts.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
