"""Independent archive result recomputation; bootstrap by source case."""
import numpy as np,json,pathlib,hashlib
R=pathlib.Path(__file__).resolve().parent
a=np.load(R/'scores.npz');m=json.loads((R/'scores.json').read_text());e=a['errors'];n=len(e)
assert n==8
methods=['slot_latest','slot_history','global_latest','global_history','global_gain'];errors={}
for k in methods:
 cost=a[k];ix=cost.argmin(1);z=e[np.arange(n),ix];r=z-e.min(1)
 assert np.array_equal(ix,m['metrics'][k]['selected'])
 assert np.allclose(z,m['metrics'][k]['errors']) and np.allclose(r,m['metrics'][k]['regret'])
 errors[k]=z
dh=a['predicted_displacement'];d=a['observed_displacement']
al=np.clip((dh*d).sum((1,2))/(np.square(dh).sum((1,2))+1.e-8),.25,1.5)
assert np.allclose(a['alpha'],al,rtol=1e-6)
rng=np.random.default_rng(2026122513);indices=rng.integers(n,size=(10000,n));diff=errors['global_gain']-errors['global_history']
res=dict(metrics_verified=len(methods), gain_verified=True, alpha_one_max_difference=float(a['base_check'].max()),gain_minus_frozen_global_error_px=float(diff.mean()),ci=np.quantile(diff[indices].mean(1),[.025,.975]).tolist(),wins=int((diff<0).sum()),ties=int((diff==0).sum()),losses=int((diff>0).sum()))
(R/'verification.json').write_text(json.dumps(res,indent=2));print(res)
