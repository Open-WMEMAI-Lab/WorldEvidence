import json,csv,time
import numpy as np
from scipy.stats import t,ttest_1samp
from simulation import H,P,S,load,verify_lock
from learners import Models,select_rows
ARMS=['knn_frozen','knn_old','knn_fresh','knn_all','knn_selective_features','knn_wrong_old','ridge_frozen','ridge_old','ridge_fresh','ridge_all','ridge_selective_features','ridge_wrong_old','fresh_ID','selective_ID','stale_ID','pooled_ID','extra_current_ID','wrong_angular_ID','menu_oracle']
def paired(x):
 x=np.asarray(x,float);m=x.mean();n=len(x);se=x.std(ddof=1)/np.sqrt(n);w=t.ppf(.975,n-1)*se;boot=x[np.random.default_rng(P['seeds']['bootstrap']).integers(0,n,(10000,n))].mean(1)
 return dict(n=n,mean_mm=float(m),t_ci95_mm=[float(m-w),float(m+w)],bootstrap_ci95_mm=np.quantile(boot,[.025,.975]).tolist(),p=float(ttest_1samp(x,0).pvalue) if se else (1. if m==0 else 0.),values=x.tolist())
def summarize(loss,regret,r,mask):
 return dict(n_histories=int(mask.sum()),mean_error_mm=float(loss[mask].mean()),mean_regret_mm=float(regret[mask].mean()),success=float((loss[mask]<=5).mean()))
def main():
 verify_lock('fit_receipt.sha256');verify_lock('analysis_code.sha256')
 rec=json.loads((H/'fit_receipt.json').read_text());ds=list(load('test'));r=select_rows(ds);goals=np.array(rec['goals_rad']);fs=ds[0]['actions'][2:,1];N=len(ds);n=len(r['seed'])
 # Shape context, current world, history type, action, endpoint coordinate.
 truth=r['truth'];L=100*np.abs(truth[:,:,1,None]-goals);O=L.min(1);R=L-O[:,None,:]
 qual={};for_code={}
 for label,mask in [('all',np.ones(n,bool)),('geometry_id',~r['ood']),('geometry_ood',r['ood'])]+[(f'code_{c}',r['code']==c) for c in range(4)]:
  qual[label]={'success':float((O[mask]<=5).mean()),'mean_error_mm':float(O[mask].mean())}
 reach=rec['dev_reach_pass'] and all(v['success']>=.90 for v in qual.values())
 bound=[];coupled=[];equal=[];qd=[];work_equal=[]
 for k,d in enumerate(ds):
  rr=R[k*12:(k+1)*12].reshape(4,3,len(fs),len(goals))
  # Same fresh inputs for each dr pair and same loss table across history types.
  for c in [0,2]:
   bound.append((rr[c,1]+rr[c+1,1]).mean(axis=0).tolist() if False else ((rr[c,1]+rr[c+1,1])/2).min(0).tolist())
   equal.append(bool(np.array_equal(d['q'][c,0],d['q'][c+1,0])))
   qd.append(float(np.max(np.abs(d['q'][c,0]-d['q'][c+1,0]))))
   coupled.append(float(1000*np.mean(np.abs(d['q'][c,2:,-1,0,0]-d['q'][c+1,2:,-1,0,0]))))
   work_equal.append(bool(np.array_equal(d['work'][c,0],d['work'][c+1,0])))
 B=np.array(bound).reshape(N,2,len(goals));Bctx=B.mean((1,2)); Bq=paired(Bctx)
 ident={'exact_fresh_pairs':sum(equal),'total_fresh_pairs':len(equal),'max_qpos_qvel_difference':max(qd),'exact_fresh_work_pairs':sum(work_equal),'bayes_floor_mm':Bq,'fraction_pair_goal_floor_gt_1mm':float((B>1).mean()),'pass':bool(all(equal) and Bctx.mean()>=2 and (B>1).mean()>=.5)}
 couple={'min_abs_offdiag_kg_m':min(float(np.abs(d['mass_matrix'][:,0,1]).min()) for d in ds),'mean_angular_factor_x_endpoint_difference_mm':float(np.mean(coupled))}
 couple['pass']=couple['min_abs_offdiag_kg_m']>=.001 and couple['mean_angular_factor_x_endpoint_difference_mm']>=1.
 preds={};models=Models()
 for fam in ['knn','ridge']:
  for mode in ['frozen','old','fresh','all','selective_features']:preds[fam+'_'+mode]=models.predict(fam,mode,r,fs)
  wrong=dict(r);alt=[]
  for d in ds:
   for c in range(4):
    for b in [0,2,3]:alt.append(d['q'][(c^b)^1,1,S['state_sampling_steps'],0].ravel())
  wrong['oldr']=np.array(alt);preds[fam+'_wrong_old']=models.predict(fam,'all',wrong,fs)
 with np.load(H/'physical_ID_predictions.npz',allow_pickle=False) as z:
  for k in z.files:
   if not k.endswith('_parameters'):preds[k]=z[k]
 preds['menu_oracle']=truth
 assert list(preds)==ARMS
 result={'contexts':N,'histories':n,'goals_rad':goals.tolist(),'query_menu_size':len(fs),'reachability':qual,'reachability_pass':bool(reach),'identifiability':ident,'coupling':couple,'arms':{},'contrasts':{},'identical_inputs':{}}
 arrays={}; losses={};records=[]
 for k in ARMS:
  p=preds[k];assert np.isfinite(p).all() and p.shape==truth.shape
  choice=np.abs(p[:,:,1,None]-goals).argmin(1);actual=np.take_along_axis(truth[:,:,1],choice,1);err=100*np.abs(actual-goals);regret=err-O
  arrays[k]=p;arrays[k+'_choice']=choice;losses[k]=regret.reshape(N,4,3,len(goals))
  a={}
  for sc in ['stable','translation_only','both_changed']:
   mask=r['scenario']==sc;a[sc]=summarize(err,regret,r,mask);a[sc]['endpoint_x_rmse_mm']=float(np.sqrt(np.mean((p[mask,:,0]-truth[mask,:,0])**2))*1000)
   a[sc]['geometry_ood']=summarize(err,regret,r,mask&r['ood'])
  result['arms'][k]=a
  c=choice.reshape(N,4,3,len(goals)); fresh_identical=np.array_equal(c[:,0::2],c[:,1::2]);hidden_identical=np.array_equal(c[:,:,1],c[:,np.arange(4)^1,2])
  result['identical_inputs'][k]={'fresh_pair_same_choices':bool(fresh_identical),'hidden_change_full_history_same_choices':bool(hidden_identical)}
  if k in ['knn_frozen','ridge_frozen','knn_fresh','ridge_fresh','fresh_ID']:assert fresh_identical,k
  if k not in ['menu_oracle','extra_current_ID']:assert hidden_identical,k
  for i in range(n):
   for j,g in enumerate(goals):
    records.append(dict(arm=k,seed=int(r['seed'][i]),code=int(r['code'][i]),oldcode=int(r['oldcode'][i]),scenario=str(r['scenario'][i]),ood=bool(r['ood'][i]),goal_rad=float(g),choice_index=int(choice[i,j]),torque_Nm=float(fs[choice[i,j]]),actual_angle_rad=float(actual[i,j]),absolute_error_mm=float(err[i,j]),oracle_error_mm=float(O[i,j]),regret_mm=float(regret[i,j]),collected_probe_abs_work_J=float(r['work'][i])))
  print(k,[(sc,round(v['mean_regret_mm'],4),round(v['success'],4)) for sc,v in a.items()],flush=True)
 sel=losses['selective_ID'];fr=losses['fresh_ID']
 contrasts={'primary_fresh_minus_selective':(fr-sel)[:,:,1,:].mean((1,2)),'stale_minus_selective':(losses['stale_ID']-sel)[:,:,1,:].mean((1,2)),'pooled_minus_selective':(losses['pooled_ID']-sel)[:,:,1,:].mean((1,2)),'knn_fresh_minus_all':(losses['knn_fresh']-losses['knn_all'])[:,:,1,:].mean((1,2)),'ridge_fresh_minus_all':(losses['ridge_fresh']-losses['ridge_all'])[:,:,1,:].mean((1,2)),'hidden_change_selective_penalty':(sel[:,:,2,:]-sel[:,:,1,:]).mean((1,2)),'selective_vs_bound':Bctx-sel[:,:,1,:].mean((1,2))}
 c={k:paired(v) for k,v in contrasts.items()};ks=['stale_minus_selective','pooled_minus_selective','knn_fresh_minus_all','ridge_fresh_minus_all'];prev=0
 for i,k in enumerate(sorted(ks,key=lambda k:c[k]['p'])):prev=max(prev,min(1.,c[k]['p']*(len(ks)-i)));c[k]['holm_p']=prev
 result['contrasts']=c;p=c['primary_fresh_minus_selective'];result['primary_pass']=bool(reach and ident['pass'] and couple['pass'] and p['mean_mm']>=2 and p['t_ci95_mm'][0]>0)
 # empirical lower bound check for all fresh-only and history-only arms, negative control average on equal-history pairs
 bound_a={};hidden_a={}
 for k,reg in losses.items():
  fresh_mean=reg[:,:,1,:].mean((1,2));hm=(((reg[:,:,1,:]+reg[:,np.arange(4)^1,2,:])/2)).mean((1,2))
  bound_a[k]=dict(mean_regret_mm=float(fresh_mean.mean()),floor_gap_mm=float((fresh_mean-Bctx).mean()))
  hidden_a[k]=dict(mean_regret_mm=float(hm.mean()),floor_gap_mm=float((hm-Bctx).mean()))
  if k in ['knn_frozen','ridge_frozen','knn_fresh','ridge_fresh','fresh_ID']:assert np.min(fresh_mean-Bctx)>-1e-8,k
  if k not in ['menu_oracle','extra_current_ID']:assert np.min(hm-Bctx)>-1e-8,k
 result['fresh_only_bound_comparison']=bound_a;result['hidden_history_bound_comparison']=hidden_a
 ids=json.loads((H/'physical_ID_receipts.json').read_text())['contexts'];est=np.array([np.c_[v['dx'],v['dr']] for v in ids]);act=np.stack([d['factors'] for d in ds]);result['ID_fit']={'all_rotational_optimizations':4*N,'converged':sum(sum(v['converged']) for v in ids),'objective_evaluations':sum(sum(v['nfev']) for v in ids),'predicted_unique_model_rollouts':sum(v['unique_pred_models'] for v in ids)*len(fs),'mean_abs_parameter_error':np.mean(np.abs(est-act),axis=(0,1)).tolist(),'max_abs_parameter_error':np.max(np.abs(est-act),axis=(0,1)).tolist()}
 arrays['pair_bound_mm']=B;np.savez_compressed(H/'predictions.npz',**arrays)
 with (H/'evaluation.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 result['evaluation_rows']=len(records);(H/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print('reach',reach,'ident',ident['pass'],'couple',couple,'primary',result['primary_pass'],p['mean_mm'],flush=True)
if __name__=='__main__':main()
