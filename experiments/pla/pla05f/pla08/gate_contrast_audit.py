"""Evaluate a same-state intervention on the feature gate with physics held fixed."""
import numpy as np,json,joblib
from pathlib import Path
R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
models={k:joblib.load(R/f'{k}.joblib') for k in ['early','delayed','delayed_state']}
rows=[]
for s in P['branch_test_seeds']:
 for c in P['branch_test_conditions']:
  z=np.load(R/'branch'/f'{s}_{c}.npz');X=z['features'];xp=X.copy();xp[:,38:]*=.85
  # exact pooled RGB matching independently recomputed from archived image.
  rgb=z['images'].astype(np.float32)/255
  pool=rgb.reshape(3,8,12,8,12,3).mean((2,4)).reshape(3,-1)
  np.testing.assert_allclose(X[:,38:],pool,atol=1e-7,rtol=0)
  np.testing.assert_array_equal(xp[:,:38],X[:,:38])
  b=z['branches'];true=b[:,1,-10:,5].mean(1)-b[:,0,-10:,5].mean(1)
  for key,m in models.items():
   a=m.predict(X[:,:38] if key=='delayed_state' else X)
   ap=m.predict(xp[:,:38] if key=='delayed_state' else xp)
   if key=='delayed_state':np.testing.assert_array_equal(a,ap)
   for k,t in enumerate(P['decision_times']):
    rows.append(dict(seed=s,condition=c,method=key,t=t,original=float(a[k]),darkened=float(ap[k]),observed_original_physics_delayed_utility=float(true[k])))
(R/'gate_contrast_audit.json').write_text(json.dumps(rows,indent=2))
for c in P['branch_test_conditions']:
 for m in models:
  d=[x for x in rows if x['condition']==c and x['method']==m]
  print(c,m,len(d),'original selected',sum(x['original']>0 for x in d),'contrast selected',sum(x['darkened']>0 for x in d),'flipped',sum((x['original']>0)!=(x['darkened']>0) for x in d),'mean score shift',np.mean([x['darkened']-x['original'] for x in d]))
