"""Recompute outcomes, information bound, parameter receipts and physical replays independently."""
import csv,json,math
from pathlib import Path
import numpy as np
from scipy.stats import ttest_1samp
from simulation import H,P,S,G,load,seeds,config,actions,digest,verify_lock,model,rollout
from learners import select_rows,features,poly,MODES
from evaluate import ARMS
def main():
 checks=0;replay=0
 def check(v):
  nonlocal checks
  assert bool(v),f'check {checks+1}';checks+=1
 for p in ['protocol_simulation.sha256','analysis_code.sha256','fit_receipt.sha256']:verify_lock(p);checks+=1
 rec=json.loads((H/'fit_receipt.json').read_text());ev=json.loads((H/'evaluation.json').read_text());sets={};allseeds=set();counts={}
 for split in ['train','development','test']:
  ds=list(load(split));sets[split]=ds;check(len(ds)==len(seeds(split))==len(list((H/'data'/split).glob('*.npz'))));roll=0
  for d in ds:
   seed=int(d['seed']);check(seed not in allseeds);allseeds.add(seed);check(str(d['split'])==split)
   g,lev,fac,ood=config(split,seed)
   for k,v in [('geom',g),('levels',lev),('factors',fac),('ood',ood),('actions',actions(split))]:check(np.array_equal(d[k],v))
   q=d['q'];work=d['work'];a=d['actions'];check(q.shape==(4,len(a),121,2,2));check(work.shape==(4,len(a),120,2))
   check(np.isfinite(q).all() and np.isfinite(work).all());check((work>=0).all())
   check(np.array_equal(q[:,:,0,0],np.broadcast_to(np.c_[np.zeros(len(a)),a[:,2]],(4,len(a),2))))
   check((q[:,:,0,1]==0).all())
   mass,hx,hy,r=g;hz=G['half_z_m'];inertia=mass/3*np.array([hy**2+hz**2,hx**2+hz**2,hx**2+hy**2])
   expected=np.stack([np.r_[mass,r,0,0,inertia,dx,dr,hx,hy,hz] for dx,dr in fac])
   check(np.allclose(d['receipts'],expected,rtol=1e-11,atol=1e-12))
   th=S['query_start_angle_rad'];mat=np.array([[mass,-mass*r*math.sin(th)],[-mass*r*math.sin(th),inertia[2]+mass*r*r]])
   check(np.allclose(d['mass_matrix'],mat,rtol=1e-11,atol=1e-12))
   # Actual fresh impulses: exact bitwise equivalence across rotational factors.
   for c in [0,2]:
    check(np.array_equal(q[c,0],q[c+1,0]));check(np.array_equal(work[c,0],work[c+1,0]));check((q[c,0,:,0,1]==0).all())
   if split!='test':check(digest(H/'data'/split/f'{seed}.npz')==rec[split.replace('development','dev')+'_hashes'][str(seed)])
   roll+=len(a)*4
  counts[split]=dict(contexts=len(ds),rollouts=roll,integration_steps=roll*120)
 # Train model bank and ridge normal equations recomputation.
 rr=select_rows(sets['train'],True);y=rr['truth'];fs=sets['train'][0]['actions'][2:,1]
 with np.load(H/'models.npz',allow_pickle=False) as z:
  check(np.array_equal(y,z['y']));check(np.array_equal(fs,z['fs']))
  for mode in MODES:
   x=features(rr,mode);v=(x-z[mode+'_mu'])/z[mode+'_std'];check(np.allclose(v,z[mode+'_bank']));check(np.allclose(x.mean(0),z[mode+'_mu']))
   phi=poly(np.c_[np.repeat(v,len(fs),axis=0),np.tile((fs-z['fmu'])/z['fstd'],len(v))]);ys=(y.reshape(-1,2)-z['ym'])/z['ys'];W=z[mode+'_W'];k=phi.T@(phi@W-ys)+10*W
   check(np.linalg.norm(k)/max(np.linalg.norm(phi.T@ys),1)<1e-8)
 # 16 actual exact raw state/work replays on two test contexts and four corners.
 for d in [sets['test'][0],sets['test'][-1]]:
  for c in range(4):
   m=model(d['geom'],*d['factors'][c])
   for a in [0,2+len(d['actions'][2:])//2]:
    q,w=rollout(m,d['actions'][a]);check(np.array_equal(q,d['q'][c,a]));check(np.array_equal(w,d['work'][c,a]));replay+=1
 # Verify development goal selection and test reachability directly.
 cand=np.array(rec['candidate_goals_rad']);goals=np.array(rec['goals_rad']);yd=np.stack([d['q'][:,2:,-1,0,1]-S['query_start_angle_rad'] for d in sets['development']])
 rate=(100*np.abs(yd[:,:,:,None]-cand).min(2)<=5).mean(0);check(np.allclose(rate,rec['dev_oracle_rates_by_code']));sel=cand[np.all(rate>=.9,axis=0)];check(np.array_equal(sel if len(sel) else cand,goals))
 ds=sets['test'];N=len(ds);r=select_rows(ds);n=len(r['seed']);A=len(ds[0]['actions'])-2
 raw=np.stack([d['q'][:,2:,-1,0,1]-S['query_start_angle_rad'] for d in ds]);B=np.empty((N,2,len(goals)))
 # Independent explicit scalar Bayes-floor computation. No trained predictor involved.
 for i in range(N):
  for j,c in enumerate([0,2]):
   for k,g in enumerate(goals):
    l0=[100*abs(v-g) for v in raw[i,c]];l1=[100*abs(v-g) for v in raw[i,c+1]]
    o0=min(l0);o1=min(l1);B[i,j,k]=min((a-o0+b-o1)/2 for a,b in zip(l0,l1))
 cmean=B.mean((1,2));check(np.allclose(cmean,ev['identifiability']['bayes_floor_mm']['values']));check(np.isclose(B.mean(),ev['identifiability']['bayes_floor_mm']['mean_mm']))
 # Each saved action decision and outcome recomputed independently from archived arrays.
 vals={};numrows=0
 with np.load(H/'predictions.npz',allow_pickle=False) as z,(H/'evaluation.csv').open() as f:
  check(np.allclose(z['pair_bound_mm'],B));reader=csv.DictReader(f)
  for arm in ARMS:
   p=z[arm];choice=z[arm+'_choice'];check(p.shape==(n,A,2) and np.isfinite(p).all());reg=np.empty((n,len(goals)))
   for i in range(n):
    true=r['truth'][i,:,1]
    for j,g in enumerate(goals):
     ix=min(range(A),key=lambda a:abs(float(p[i,a,1])-g));check(ix==choice[i,j])
     error=100*abs(true[ix]-g);oracle=min(100*abs(v-g) for v in true);row=next(reader);numrows+=1
     check(row['arm']==arm and int(row['seed'])==r['seed'][i] and int(row['code'])==r['code'][i] and int(row['oldcode'])==r['oldcode'][i] and row['scenario']==r['scenario'][i] and float(row['goal_rad'])==g)
     check(int(row['choice_index'])==ix and abs(float(row['absolute_error_mm'])-error)<1e-8 and abs(float(row['oracle_error_mm'])-oracle)<1e-8 and abs(float(row['regret_mm'])-(error-oracle))<1e-8)
     check(abs(float(row['collected_probe_abs_work_J'])-r['work'][i])<1e-10)
     reg[i,j]=error-oracle
   vals[arm]=reg.reshape(N,4,3,len(goals))
   c=choice.reshape(N,4,3,len(goals))
   if arm in ['knn_fresh','ridge_fresh','fresh_ID','knn_frozen','ridge_frozen']:
    check(np.array_equal(c[:,0::2],c[:,1::2]));check(np.all(vals[arm][:,:,1].mean((1,2))>=cmean-1e-8))
   if arm not in ['extra_current_ID','menu_oracle']:
    check(np.array_equal(c[:,:,1],c[:,np.arange(4)^1,2]));check(np.all(((vals[arm][:,:,1]+vals[arm][:,np.arange(4)^1,2])/2).mean((1,2))>=cmean-1e-8))
  check(next(reader,None) is None);check(numrows==ev['evaluation_rows'])
 # independent reg differences
 for k,v in [('primary_fresh_minus_selective',(vals['fresh_ID']-vals['selective_ID'])[:,:,1].mean((1,2))),('stale_minus_selective',(vals['stale_ID']-vals['selective_ID'])[:,:,1].mean((1,2))),('pooled_minus_selective',(vals['pooled_ID']-vals['selective_ID'])[:,:,1].mean((1,2))),('hidden_change_selective_penalty',(vals['selective_ID'][:,:,2]-vals['selective_ID'][:,:,1]).mean((1,2))),('knn_fresh_minus_all',(vals['knn_fresh']-vals['knn_all'])[:,:,1].mean((1,2))),('ridge_fresh_minus_all',(vals['ridge_fresh']-vals['ridge_all'])[:,:,1].mean((1,2)))]:
  a=ev['contrasts'][k];check(np.allclose(v,a['values']));check(np.isclose(v.mean(),a['mean_mm']));check(np.isclose(ttest_1samp(v,0).pvalue,a['p']))
 # Independently execute predicted ID dynamics for sampled fixed choices from fitted parameter arrays.
 idreplay=0
 with np.load(H/'physical_ID_predictions.npz',allow_pickle=False) as z:
  for k in ['fresh_ID','selective_ID','stale_ID','pooled_ID','extra_current_ID','wrong_angular_ID']:
   for j in [0,12*N-1]:
    d=ds[j//12];par=z[k+'_parameters'][j];m=model(d['geom'],*par);a=A//2;v=rollout(m,d['actions'][2+a],False);check(np.array_equal(v,z[k][j,a]));idreplay+=1
 out={'checks_passed':checks,'exact_raw_replays':replay,'exact_ID_prediction_replays':idreplay,'evaluation_rows_recomputed':numrows,'splits':counts,'no_gpu':True,'test_hashes':{str(d['seed']):digest(H/'data/test'/f"{d['seed']}.npz") for d in ds}}
 (H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='test_hashes'})
if __name__=='__main__':main()
