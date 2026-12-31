"""Evaluate parametric physical identification with known mechanism structure."""
import time,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize_scalar
from simulation import H,P,S,model,rollout,load,verify_lock
def dx_fit(g,qs):
 num=0.;den=0.
 for q in qs:
  v=q[:,1,0];f=np.r_[np.full(S['active_steps'],S['fresh_probe'][0]),np.zeros(S['steps']-S['active_steps'])]
  num+=v[1:]@(f-g[0]*np.diff(v)/S['dt']);den+=v[1:]@v[1:]
 return float(np.clip(num/den,.001,4.))
def rot_fit(g,dx,q):
 def objective(dr):
  m=model(g,dx,dr);r,_=rollout(m,S['angular_probe']);delta=(r[:,0]-q[:,0])*[1.,.1];return float(np.mean(delta**2))
 z=minimize_scalar(objective,bounds=(.001,.30),method='bounded',options={'xatol':1e-8})
 return float(z.x),bool(z.success),int(z.nfev),float(z.fun)
def per_context(job):
 d,prior=job;g=d['geom'];Q=d['q'];dx=[dx_fit(g,[Q[c,0]]) for c in range(4)];dr=[rot_fit(g,dx[c],Q[c,1]) for c in range(4)];cache={};preds={k:[] for k in ['fresh_ID','selective_ID','stale_ID','pooled_ID','extra_current_ID','wrong_angular_ID']};params={k:[] for k in preds}
 def pred(x,r):
  key=(float(x),float(r))
  if key not in cache:
   m=model(g,*key);cache[key]=np.stack([rollout(m,a,False) for a in d['actions'][2:]])
  return cache[key]
 for c in range(4):
  for b in [0,2,3]:
   o=c^b
   choices={'fresh_ID':(dx[c],prior),'selective_ID':(dx[c],dr[o][0]),'stale_ID':(dx[o],dr[o][0]),'pooled_ID':(dx_fit(g,[Q[c,0],Q[o,0]]),dr[o][0]),'extra_current_ID':(dx[c],dr[c][0]),'wrong_angular_ID':(dx[c],dr[o^1][0])}
   for k,p in choices.items():preds[k].append(pred(*p));params[k].append(p)
 return dict(seed=int(d['seed']),dx=dx,dr=[v[0] for v in dr],converged=[v[1] for v in dr],nfev=[v[2] for v in dr],fit_mse=[v[3] for v in dr],unique_pred_models=len(cache)),{k:np.stack(v) for k,v in preds.items()},{k:np.array(v) for k,v in params.items()}
def main():
 verify_lock('fit_receipt.sha256');verify_lock('analysis_code.sha256')
 rec=json.loads((H/'fit_receipt.json').read_text());ds=list(load('test'));prior=rec['prior_rotation_damping'];t=time.perf_counter();receipts=[];pred={};params={}
 with ProcessPoolExecutor(max_workers=6) as ex:
  for i,(r,p,v) in enumerate(ex.map(per_context,[(d,prior) for d in ds])):
   receipts.append(r)
   for k,x in p.items():pred.setdefault(k,[]).append(x)
   for k,x in v.items():params.setdefault(k,[]).append(x)
   if (i+1)%8==0 or i+1==len(ds):print('identified',i+1,flush=True)
 np.savez_compressed(H/'physical_ID_predictions.npz',**{k:np.concatenate(v) for k,v in pred.items()},**{k+'_parameters':np.concatenate(v) for k,v in params.items()})
 (H/'physical_ID_receipts.json').write_text(json.dumps(dict(contexts=receipts,seconds=time.perf_counter()-t),indent=2)+'\n'); print('seconds',time.perf_counter()-t)
if __name__=='__main__':main()
