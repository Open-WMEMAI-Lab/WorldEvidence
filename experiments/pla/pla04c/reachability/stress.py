import json,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import least_squares
from simulation import H,P,S,load,model,rollout,verify_lock
from physical_id import dx_fit,rot_fit
def noise(q,seed):
 rng=np.random.default_rng(seed);n=q.copy();n[1:,0]+=rng.normal(0,[.001,.01],(len(q)-1,2));n[1:,1]+=rng.normal(0,[.01,.1],(len(q)-1,2));return n
def fit_rich(g,q,a):
 def fun(v):
  z,_=rollout(model(g,*v),a)
  return ((z[:,0]-q[:,0])*[1,.1]).ravel()
 sol=least_squares(fun,[.8,.06],bounds=([.001,.001],[4,.3]),x_scale=[1,.1],ftol=1e-9,xtol=1e-9,gtol=1e-9,max_nfev=60)
 return sol.x,bool(sol.success),int(sol.nfev),float(np.mean(sol.fun**2))
def runner(job):
 d,prior,action=job;g=d['geom'];Q=d['q'];seed=int(d['seed']);out={};rr=[];rw=[];fits=[];pred=[];cache={}
 def ep(dx,dr):
  key=(float(dx),float(dr))
  if key not in cache:
   m=model(g,*key);cache[key]=np.stack([rollout(m,a,False) for a in d['actions'][2:]])
  return cache[key]
 for c in range(4):
  m=model(g,*d['factors'][c]);q,w=rollout(m,action);rr.append(q);rw.append(w)
  for nm,z in [('clean',q),('noisy',noise(q,seed*100+30+c))]:
   p,s,n,err=fit_rich(g,z,action);fits.append(dict(code=c,noise=nm,params=p.tolist(),success=s,nfev=n,mse=err));out.setdefault('rich_'+nm,[]).append(ep(*p))
 qn=np.empty_like(Q[:,:2])
 for c in range(4):
  qn[c,0]=noise(Q[c,0],seed*100+10+(c>>1));qn[c,1]=noise(Q[c,1],seed*100+20+c)
 dx=[dx_fit(g,[qn[c,0]]) for c in range(4)];dr=[rot_fit(g,dx[c],qn[c,1]) for c in range(4)]
 for c in range(4):
  for sc,b in [('translation_only',2),('both_changed',3)]:
   o=c^b
   for name,params in [('fresh_noisy',(dx[c],prior)),('selective_noisy',(dx[c],dr[o][0])),('extra_noisy',(dx[c],dr[c][0]))]:out.setdefault(name+'_'+sc,[]).append(ep(*params))
 return dict(seed=seed,rich_fits=fits,weak_dx=dx,weak_dr=[x[0] for x in dr],weak_rotation_fit_success=[x[1] for x in dr],unique_endpoint_model_count=len(cache)),{k:np.stack(v) for k,v in out.items()},np.stack(rr),np.stack(rw),qn
def main():
 verify_lock('stress_lock.sha256');verify_lock('fit_receipt.sha256')
 p=json.loads((H/'stress_protocol.json').read_text());rec=json.loads((H/'fit_receipt.json').read_text());ds=list(load('test'));goal=np.array(rec['goals_rad']);truth=np.stack([d['q'][:,2:,-1,0,1]-S['query_start_angle_rad'] for d in ds]);O=(100*np.abs(truth[...,None]-goal)).min(2);t=time.perf_counter();rows=[];preds={};qs=[];ws=[];qn=[]
 with ProcessPoolExecutor(max_workers=6) as e:
  for i,(r,v,q,w,nq) in enumerate(e.map(runner,[(d,rec['prior_rotation_damping'],p['rich_probe']) for d in ds])):
   rows.append(r);qs.append(q);ws.append(w);qn.append(nq)
   for k,x in v.items():preds.setdefault(k,[]).append(x)
   if (i+1)%8==0 or i+1==len(ds):print('stress',i+1,flush=True)
 pred={k:np.stack(v) for k,v in preds.items()};qs=np.stack(qs);ws=np.stack(ws);qn=np.stack(qn)
 # all outcomes derived from actual heldout trials; no test outcomes in optimizer
 results={};choices={}
 for k,v in pred.items():
  c=np.abs(v[...,1,None]-goal).argmin(2);a=np.take_along_axis(truth,c,2);err=100*np.abs(a-goal);rg=err-O
  results[k]=dict(mean_error_mm=float(err.mean()),mean_regret_mm=float(rg.mean()),success_fraction=float((err<=5).mean()))
  choices[k+'_choice']=c
 result={'contexts':len(ds),'rich_actual_rollouts':4*len(ds),'rich_actual_probe_work_mean_J':float(ws.sum((2,3)).mean()),'weak_actual_probe_work_mean_J':float(np.mean([d['work'][:,0].sum((1,2)).mean() for d in ds])),'rich_exact_fit_success':sum(f['success'] for r in rows for f in r['rich_fits'] if f['noise']=='clean'),'rich_noisy_fit_success':sum(f['success'] for r in rows for f in r['rich_fits'] if f['noise']=='noisy'),'fits_each':4*len(ds),'weak_noisy_rot_fit_success':sum(sum(r['weak_rotation_fit_success']) for r in rows),'results':results,'seconds':time.perf_counter()-t}
 np.savez_compressed(H/'stress_evidence.npz',rich_q=qs,rich_work=ws,noisy_weak_q=qn,**pred,**choices)
 (H/'stress_fit_receipts.json').write_text(json.dumps(rows,indent=2)+'\n');(H/'stress_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(result,flush=True)
if __name__=='__main__':main()
