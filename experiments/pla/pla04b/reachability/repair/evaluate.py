"""All test outcomes retained. Independent context is the statistical unit."""
import json,csv,time
import numpy as np
from scipy.stats import t,ttest_1samp
from simulation import H,P,S,load,digest,verify_hash
from learners import Predictors,rows,predict_all
ARMS=['frozen','old','fresh','full','wrong_old','oracle_gate','blind_gate','random_gate','menu_oracle']
def paired(v):
 v=np.asarray(v,dtype=float);n=len(v);m=v.mean();se=v.std(ddof=1)/np.sqrt(n);w=t.ppf(.975,n-1)*se
 p=ttest_1samp(v,0).pvalue if se else (1. if m==0 else 0.)
 rng=np.random.default_rng(P['seeds']['bootstrap']);b=v[rng.integers(0,n,(10000,n))].mean(1)
 return dict(n=n,mean_mm=float(m),t_ci95_mm=[float(m-w),float(m+w)],bootstrap_ci95_mm=np.quantile(b,[.025,.975]).tolist(),p=float(p),values=v.tolist())
def physical_check(ds):
 errors=[];contacts=0;diffs={str(b):[] for b in P['factors']['code_bits']};work=[]
 for d in ds:
  z=d['qpos'];e=[]
  for l in range(2):
   # lane0: 0 vs 2,1 vs3; lane1: 0 vs1,2 vs3
   for a,b in ([(0,2),(1,3)] if l==0 else [(0,1),(2,3)]):
    e.append(float(np.abs(z[a,:,:,l]-z[b,:,:,l]).max()))
   r=1 if l==0 else 2;diffs[str(d['flips'][l])].append(float(np.abs(z[r,3:,-1,l,1]-z[0,3:,-1,l,1]).mean()*1000))
  errors.append(max(e));contacts+=int((d['contact'][:,:3].sum(2)>0).sum());work.extend(d['abs_work_j'].sum(axis=2).ravel().tolist())
 return {'max_cross_lane_position_error_m':max(errors),'independence_pass':max(errors)<=1e-7,'support_lane_trajectory_contact_count':contacts,'support_lane_trajectory_count':len(ds)*4*3*2,'factor_endpoint_difference_mm':{k:dict(n=len(v),mean=float(np.mean(v))) for k,v in diffs.items()},'mean_abs_work_j_all_lane_trajectories':float(np.mean(work))}
def summarize_loss(loss,reg,lane,flag,ood,code):
 def s(mask):
  return {'n_lane_regime':int(mask.sum()),'absolute_error_mm':float(loss[mask].mean()),'success_fraction':float((loss[mask]<=10).mean())}
 return {'all':s(np.ones(len(reg),bool)),'single_changed':s(np.isin(reg,[1,2])&flag),'single_unchanged':s(np.isin(reg,[1,2])&~flag),'stable':s(reg==0),'both_changed':s(reg==3),'geometry_ood':s(ood),'geometry_id':s(~ood),'heldout_code':s(np.isin(code,[3,4]))}
def main():
 verify_hash('protocol_and_simulation.sha256');verify_hash('analysis_code.sha256');verify_hash('fit_receipt.sha256')
 rec=json.loads((H/'fit_receipt.json').read_text());ds=list(load('test'));r=rows(ds);fs=ds[0]['forces'][3:];g=np.array(rec['goals_mm']);truth=r['truth'][:,:,-1]*1000
 oracle=np.abs(truth[:,:,None]-g).min(1);reach=summarize_loss(oracle,r['regime'],r['lane'],r['flags'],r['ood'],r['code'])
 reach_pass=all(reach[k]['success_fraction']>=.90 for k in ['all','single_changed','single_unchanged','stable','both_changed','geometry_ood'])
 testphys=physical_check(ds);res={'test_contexts':len(ds),'test_lane_regime_rows':len(truth),'query_menu_size':len(fs),'goals_mm':g.tolist(),'reachability':reach,'reachability_pass':reach_pass,'physics':testphys,'families':{}}
 mods=Predictors();all_arrays={};records=[];N=len(ds);rng=np.random.default_rng(422998);random=rng.random(len(truth))<.5
 for fam in ['knn','ridge']:
  p,score=predict_all(mods,fam,r,fs)
  # Wrong old intentionally swaps lane identity while maintaining fresh evidence and geometry.
  wrongidx=np.arange(len(truth))^1
  p['wrong_old']=mods.predict(fam,r['geom'],r['old'][wrongidx],r['fresh'],'full',fs)
  det=score>rec['gates'][fam]['threshold_mm']
  for key,flag in [('oracle_gate',r['flags']),('blind_gate',det),('random_gate',random)]:p[key]=np.where(flag[:,None,None],p['fresh'],p['full'])
  p['menu_oracle']=r['truth']
  ef={};los={}
  for arm in ARMS:
   pred=p[arm];assert np.isfinite(pred).all()
   choice=np.abs(pred[:,:,-1,None]*1000-g).argmin(1)
   actual=np.take_along_axis(truth,choice,axis=1);loss=np.abs(actual-g);regret=loss-oracle
   all_arrays[f'{fam}_{arm}']=pred.astype(np.float32);all_arrays[f'{fam}_{arm}_choice']=choice
   # float64 raw predictions saved to avoid rounding changing exact tie choice
   all_arrays[f'{fam}_{arm}']=pred
   los[arm]=loss.mean(1).reshape(N,4,2)
   ef[arm]=summarize_loss(loss,r['regime'],r['lane'],r['flags'],r['ood'],r['code'])
   ef[arm]['mean_regret_mm']=float(regret.mean());ef[arm]['trajectory_rmse_mm']=float(np.sqrt(np.mean((pred-r['truth'])**2))*1000)
   for j in range(len(truth)):
    for i,goal in enumerate(g):
     records.append(dict(family=fam,arm=arm,seed=int(r['seed'][j]),regime=int(r['regime'][j]),lane=int(r['lane'][j]),changed=bool(r['flags'][j]),physical_code=int(r['code'][j]),flip_bit=int(r['flip'][j]),ood=bool(r['ood'][j]),goal_mm=int(goal),choice_index=int(choice[j,i]),force_N=float(fs[choice[j,i]]),actual_mm=float(actual[j,i]),error_mm=float(loss[j,i]),oracle_error_mm=float(oracle[j,i]),regret_mm=float(regret[j,i]),acquired_abs_work_j=float(r['work'][j])))
   print(fam,arm,ef[arm]['all']['absolute_error_mm'],ef[arm]['all']['success_fraction'],flush=True)
  rdiff=los['fresh']-los['full'];R=(rdiff[:,1,1]+rdiff[:,2,0])/2;I=-(rdiff[:,1,0]+rdiff[:,2,1])/2
  def pair(u,v):return (los[u]-los[v])[:,1:3,:].mean((1,2))
  c={'primary_interaction':paired(R+I),'retention_R':paired(R),'invalidation_I':paired(I),'fresh_minus_oracle':paired(pair('fresh','oracle_gate')),'full_minus_oracle':paired(pair('full','oracle_gate')),'random_minus_blind':paired(pair('random_gate','blind_gate')),'fresh_minus_blind':paired(pair('fresh','blind_gate')),'full_minus_blind':paired(pair('full','blind_gate'))}
  keys=['retention_R','invalidation_I','fresh_minus_oracle','full_minus_oracle','random_minus_blind']
  prev=0.
  for j,k in enumerate(sorted(keys,key=lambda k:c[k]['p'])):
   prev=max(prev,min(1.,c[k]['p']*(len(keys)-j)));c[k]['holm_p']=prev
  joint=reach_pass and testphys['independence_pass'] and c['primary_interaction']['p']<.05 and c['primary_interaction']['mean_mm']>0 and all(c[k]['holm_p']<.05 and c[k]['mean_mm']>=1 for k in ['retention_R','invalidation_I'])
  flags=r['flags'];gate={'threshold_mm':rec['gates'][fam]['threshold_mm'],'TP':int(np.sum(det&flags)),'TN':int(np.sum(~det&~flags)),'FP':int(np.sum(det&~flags)),'FN':int(np.sum(~det&flags)),'balanced_accuracy':float(.5*(det[flags].mean()+(~det[~flags]).mean())),'by_changed_factor':{}}
  for bit in [4,2,1]:
   mask=flags&(r['flip']==bit);gate['by_changed_factor'][str(bit)]={'n':int(mask.sum()),'detected':int(np.sum(det&mask))}
  all_arrays[fam+'_score']=score;all_arrays[fam+'_detected']=det
  res['families'][fam]={'arms':ef,'contrasts':c,'joint_practical_pass':bool(joint),'gate':gate}
  print(fam,'primary',c['primary_interaction']['mean_mm'],'R',c['retention_R']['mean_mm'],'I',c['invalidation_I']['mean_mm'],'joint',joint,flush=True)
 all_arrays['random_gate_mask']=random
 np.savez_compressed(H/'predictions.npz',**all_arrays)
 with (H/'evaluation.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 res['evaluation_rows']=len(records);res['prediction_trajectories']=len(truth)*len(fs)*len(ARMS)*2
 (H/'evaluation.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
 print('done',len(records),flush=True)
if __name__=='__main__':main()
