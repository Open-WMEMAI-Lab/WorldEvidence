import json
import numpy as np
from simulation import H,load,S,model,rollout,verify_lock
from stress import noise,fit_rich
def main():
 verify_lock('stress_lock.sha256');verify_lock('fit_receipt.sha256');n=2
 def check(x):
  nonlocal n
  assert bool(x),n+1;n+=1
 p=json.loads((H/'stress_protocol.json').read_text());res=json.loads((H/'stress_results.json').read_text());fit=json.loads((H/'fit_receipt.json').read_text());receipts=json.loads((H/'stress_fit_receipts.json').read_text());ds=list(load('test'));goals=np.array(fit['goals_rad']);truth=np.stack([d['q'][:,2:,-1,0,1]-S['query_start_angle_rad'] for d in ds]);O=(100*np.abs(truth[...,None]-goals)).min(2);count=0;replays=0
 with np.load(H/'stress_evidence.npz',allow_pickle=False) as z:
  for i,d in enumerate(ds):
   seed=int(d['seed']);check(receipts[i]['seed']==seed)
   for c in range(4):
    # Independently regenerate every noisy support record and every rich physical trajectory.
    check(np.array_equal(z['noisy_weak_q'][i,c,0],noise(d['q'][c,0],seed*100+10+(c>>1))))
    check(np.array_equal(z['noisy_weak_q'][i,c,1],noise(d['q'][c,1],seed*100+20+c)))
    m=model(d['geom'],*d['factors'][c]);q,w=rollout(m,p['rich_probe']);check(np.array_equal(q,z['rich_q'][i,c]));check(np.array_equal(w,z['rich_work'][i,c]));replays+=1
  for k,s in res['results'].items():
   pred=z[k];saved=z[k+'_choice'];err=np.empty(saved.shape)
   for i in range(len(ds)):
    for c in range(4):
     for j,g in enumerate(goals):
      ix=min(range(truth.shape[2]),key=lambda a:abs(float(pred[i,c,a,1])-g));check(ix==saved[i,c,j]);err[i,c,j]=100*abs(truth[i,c,ix]-g);count+=1
   check(np.isclose(err.mean(),s['mean_error_mm']));check(np.isclose((err-O).mean(),s['mean_regret_mm']));check(np.isclose((err<=5).mean(),s['success_fraction']))
  check(np.isclose(z['rich_work'].sum((2,3)).mean(),res['rich_actual_probe_work_mean_J']))
  # Replay two fits (clean and noisy) without using test physical labels.
  for i in [0,len(ds)-1]:
   d=ds[i]
   for mode in ['clean','noisy']:
    q=z['rich_q'][i,0];q=q if mode=='clean' else noise(q,int(d['seed'])*100+30)
    par,ok,ne,mse=fit_rich(d['geom'],q,p['rich_probe'])
    a=next(v for v in receipts[i]['rich_fits'] if v['code']==0 and v['noise']==mode)
    check(np.allclose(par,a['params'],rtol=1e-10,atol=1e-11));check(ok==a['success']);check(np.isclose(mse,a['mse']))
 out=dict(checks_passed=n,exact_rich_raw_replays=replays,goal_choices_recomputed=count,independent_fit_replays=4,no_gpu=True)
 (H/'stress_verification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
