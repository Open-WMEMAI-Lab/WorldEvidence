"""Independent archival integrity, simulator replay, and decision-statistic recomputation."""
import csv,json,itertools,math
import numpy as np
from scipy.stats import ttest_1samp
from simulation import H,P,S,G,F,seeds,load,forces,config,model,sim,digest,verify_hash
from learners import sample,rows,features,bank,pol
from evaluate import ARMS

def main():
 checks=0
 def check(v):
  nonlocal checks
  assert bool(v),f'check {checks+1}';checks+=1
 for n in ['protocol_and_simulation.sha256','analysis_code.sha256','fit_receipt.sha256']:verify_hash(n);checks+=1
 fit=json.loads((H/'fit_receipt.json').read_text());res=json.loads((H/'evaluation.json').read_text())
 used=set();counts={};all_data={}
 for split in ['train','development','test']:
  ds=list(load(split));all_data[split]=ds;check(len(ds)==len(seeds(split))==len(list((H/'data'/split).glob('*.npz'))))
  counts[split]={'contexts':len(ds),'simulator_rollouts':0,'lane_trajectories':0,'integration_steps':0}
  for d in ds:
   seed=int(d['seed']);check(seed not in used);used.add(seed);check(str(d['split'])==split)
   hx,gap,ood,lev,codes,flips,factors=config(split,seed)
   for k,v in [('hx',hx),('gap',gap),('ood',ood),('levels',lev),('codes',codes),('flips',flips),('factors',factors),('forces',forces(split))]:check(np.array_equal(d[k],v))
   n=len(codes);na=len(d['forces']);check(d['qpos'].shape==d['qvel'].shape==(n,na,161,2,2));check(d['contact'].shape==d['abs_work_j'].shape==(n,na,160,2))
   check(np.all(d['qpos'][:,:,0]==0) and np.all(d['qvel'][:,:,0]==0))
   check(np.isfinite(d['qpos']).all() and np.isfinite(d['qvel']).all() and np.isfinite(d['abs_work_j']).all())
   check((d['abs_work_j']>=0).all() and (d['contact']>=0).all())
   check(np.allclose(d['receipts'][...,:3],d['factors']));check(np.allclose(d['receipts'][...,3],hx[None]));check(np.allclose(d['receipts'][...,4],G['pusher_mass_kg']))
   if split!='test':
    check(not np.isin(codes,F['heldout_codes']).any())
    check(digest(H/'data'/split/f'{seed}.npz')==fit[('train' if split=='train' else 'dev')+'_sha256'][str(seed)])
   if split!='train':
    for l in range(2):
     other=2 if l==0 else 1;own=1 if l==0 else 2
     check(np.array_equal(d['factors'][0,l],d['factors'][other,l]));check(np.array_equal(d['factors'][own,l],d['factors'][3,l]))
     check(np.count_nonzero(d['factors'][0,l]!=d['factors'][own,l])==1)
   counts[split]['simulator_rollouts']+=n*na;counts[split]['lane_trajectories']+=n*na*2;counts[split]['integration_steps']+=n*na*160
 # Independently check training bank and ridge normal equation residual: all learned parameters, no test columns.
 g,o,f,y,fs=bank()
 with np.load(H/'models.npz',allow_pickle=False) as z:
  check(np.array_equal(y,z['ybank']));check(np.array_equal(fs,z['train_forces']))
  for mode in ['frozen','old','fresh','full']:
   x=features(g,o,f,mode);v=(x-z[mode+'_mean'])/z[mode+'_std'];check(np.allclose(v,z[mode+'_bank']));check(np.allclose(x.mean(0),z[mode+'_mean']));check(np.allclose(np.maximum(x.std(0),.001),z[mode+'_std']))
   a=len(fs);xq=np.concatenate([np.repeat(v,a,axis=0),np.tile((fs-z['force_mean'])/z['force_std'],len(v))[:,None]],axis=1);phi=pol(xq);ys=(y.reshape(-1,16)-z['y_mean'])/z['y_std'];w=z[mode+'_W'];resid=phi.T@(phi@w-ys)+10*w
   check(np.linalg.norm(resid)/max(np.linalg.norm(phi.T@ys),1)<1e-8)
 # Repeat actual paths (new contexts, actual force samples, raw states and contact/work).
 replay=0
 for d in [all_data['test'][0],all_data['test'][-1]]:
  for r in [0,1,2,3]:
   m=model(d['hx'],d['gap'],d['factors'][r])
   for a in [2,3+len(d['forces'][3:])//2]:
    out=sim(m,d['forces'][a]);replay+=1
    for k,v in zip(['qpos','qvel','contact','abs_work_j'],out):check(np.array_equal(v,d[k][r,a]))
 # Recompute independence across all test trajectories and independent oracle goal qualification.
 err=max(float(np.abs(d['qpos'][a,:,:,l]-d['qpos'][b,:,:,l]).max()) for d in all_data['test'] for l in [0,1] for a,b in ([(0,2),(1,3)] if l==0 else [(0,1),(2,3)]))
 check(np.isclose(err,res['physics']['max_cross_lane_position_error_m'],atol=1e-12))
 dev=rows(all_data['development']);cand=np.array(fit['dev_goal_candidates_mm'])
 reach=(np.abs(dev['truth'][:,:,-1,None]*1000-cand).min(1)<=10).mean(0)
 check(np.allclose(reach,fit['dev_oracle_reachability']));expected=cand[reach>=.9] if np.any(reach>=.9) else cand;check(np.array_equal(expected,fit['goals_mm']))
 r=rows(all_data['test']);n=len(r['seed']);truth=r['truth'][:,:,-1]*1000;goals=np.array(fit['goals_mm'])
 k=len(goals);scores={};N=len(all_data['test']);expected_rows=2*len(ARMS)*n*k
 # Every arm's predictions, choices, measured outcomes, actual error and regret independently rederived.
 with np.load(H/'predictions.npz',allow_pickle=False) as z, (H/'evaluation.csv').open() as f:
  reader=csv.DictReader(f)
  for fam in ['knn','ridge']:
   scores[fam]={};det=z[fam+'_score']>fit['gates'][fam]['threshold_mm'];check(np.array_equal(det,z[fam+'_detected']))
   flag=r['flags'];gate=res['families'][fam]['gate']
   for key,a in [('TP',det&flag),('TN',~det&~flag),('FP',det&~flag),('FN',~det&flag)]:check(gate[key]==a.sum())
   fresh=z[fam+'_fresh'];full=z[fam+'_full']
   for arm,mask in [('oracle_gate',flag),('blind_gate',det),('random_gate',z['random_gate_mask'])]:check(np.array_equal(z[fam+'_'+arm],np.where(mask[:,None,None],fresh,full)))
   for arm in ARMS:
    p=z[fam+'_'+arm];choice=z[fam+'_'+arm+'_choice'];check(p.shape==r['truth'].shape and np.isfinite(p).all())
    # Use stable Python min (different implementation from numpy argmin).
    actual_errors=np.empty((n,k))
    for i in range(n):
     a=truth[i]
     for j,g0 in enumerate(goals):
      c=min(range(len(a)),key=lambda ix:abs(float(p[i,ix,-1])*1000-g0));check(c==choice[i,j])
      oracle=min(abs(a-g0));loss=abs(a[c]-g0);actual_errors[i,j]=loss
      row=next(reader);check(row['family']==fam and row['arm']==arm and int(row['seed'])==r['seed'][i] and int(row['regime'])==r['regime'][i] and int(row['lane'])==r['lane'][i] and int(row['goal_mm'])==g0)
      check(int(row['choice_index'])==c and abs(float(row['actual_mm'])-a[c])<1e-8 and abs(float(row['error_mm'])-loss)<1e-8 and abs(float(row['regret_mm'])-(loss-oracle))<1e-8 and abs(float(row['oracle_error_mm'])-oracle)<1e-8)
      check(abs(float(row['acquired_abs_work_j'])-r['work'][i])<1e-12)
    scores[fam][arm]=actual_errors.mean(1).reshape(N,4,2)
    check(np.isclose(actual_errors.mean(),res['families'][fam]['arms'][arm]['all']['absolute_error_mm']))
    check(np.isclose((actual_errors<=10).mean(),res['families'][fam]['arms'][arm]['all']['success_fraction']))
  check(next(reader,None) is None);check(res['evaluation_rows']==expected_rows)
 for fam,m in scores.items():
  delta=m['fresh']-m['full'];rv=(delta[:,1,1]+delta[:,2,0])/2;iv=-(delta[:,1,0]+delta[:,2,1])/2
  for name,v in [('primary_interaction',rv+iv),('retention_R',rv),('invalidation_I',iv)]:
   c=res['families'][fam]['contrasts'][name];check(np.allclose(v,c['values']));check(np.isclose(v.mean(),c['mean_mm']));check(np.isclose(ttest_1samp(v,0).pvalue,c['p']))
 out={'checks_passed':checks,'exact_trajectory_replays':replay,'splits':counts,'evaluation_rows_recomputed':expected_rows,'no_gpu':True,'test_hashes':{str(d['seed']):digest(H/'data'/'test'/f"{d['seed']}.npz") for d in all_data['test']}}
 (H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='test_hashes'})
if __name__=='__main__':main()
