"""Explore subgroup sensitivity after the primary analysis using descriptive statistics."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).parent
P=json.loads((H/'decision_protocol.json').read_text())
groups=[]
for bit in [1,2,3,4,5,6,7]:
 rows=[]
 for seed in P['seeds']:
  m=np.load(H/'metrics'/f'{seed}.npz');pairs=m['pairs'];sel=(pairs[:,0]^pairs[:,1])==bit;assert sel.sum()==4
  for mode,ix in [('object_two_histories',3),('object_and_pusher_two_histories',4)]:
   mask=m['dist'][ix]<=.01+1e-12; b=m['mixed']
   rows.append(dict(seed=seed,mode=mode,pairs=4,ambig_fraction=float(mask[sel].mean()),decision_ambig_fraction=float((mask[sel]&(b[sel].max(1)>1e-9)).mean()),mean_max_regret_mm=float((mask[sel]*b[sel].max(1)*1000).mean())))
 for mode in ['object_two_histories','object_and_pusher_two_histories']:
  rr=[r for r in rows if r['mode']==mode];groups.append(dict(bits=bit,changed=[k for j,k in [(4,'mass'),(2,'friction'),(1,'damping')] if bit&j],mode=mode,contexts=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ['ambig_fraction','decision_ambig_fraction','mean_max_regret_mm']}))
(H/'factor_sensitivity.json').write_text(json.dumps(dict(status='exploratory following primary',groups=groups),indent=2))
for g in groups: print(g)
