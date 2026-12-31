import copy, numpy as np
from physics import make_model, start, MODES, ACTIONS,step,risk_trace
from native import macro
checks=0
for mode in MODES:
 for domain in ('box','cylinder','tether'):
  m=make_model(mode,domain);a=start(m,(.24,-.15));b=copy.copy(a)
  for k in np.random.default_rng(20261227).integers(0,17,16):
   x=step(m,a,ACTIONS[k]);y,r=macro(m,b,k,True)
   assert np.array_equal(x,y) and np.array_equal(r,risk_trace(x)[0]), (mode,domain,k)
   checks+=1
print('Exact full-microstep comparisons:',checks)
