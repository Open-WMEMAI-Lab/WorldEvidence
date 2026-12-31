import json,sys
import numpy as np
from generate import P,ROOT,GOALS,load
sp=sys.argv[1];ds=list(load(sp))
x=np.stack([d['query_state'][:,0,:,-1,1] for d in ds]);err=np.min(np.abs(x[...,None]-GOALS),axis=2)
v=(err<=P['success_tolerance_m']).mean(axis=(0,2))
res=dict(split=sp,contexts=len(ds),regime_success=v.tolist(),mean_oracle_error_mm=float(err.mean()*1000),qualification=bool((v>=P['goal_reachability_gate']).all()))
print(json.dumps(res,indent=2));(ROOT/f'qualification_{sp}.json').write_text(json.dumps(res,indent=2)+'\n')
