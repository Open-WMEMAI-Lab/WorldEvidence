"""Evaluate action choices from frozen fitted predictions."""
import json,sys,csv
import numpy as np,pandas as pd,joblib
from scipy.stats import t,ttest_1samp
from generate import ROOT,P,load,inputs,target
from fit import predict
R=ROOT/'models'
def ci(x):
    x=np.asarray(x,dtype=float);m=float(x.mean());sd=x.std(ddof=1)
    if sd<1e-14:return dict(n=len(x),mean=m,ci=[m,m],p=None)
    return dict(n=len(x),mean=m,ci=list(map(float,t.interval(.95,len(x)-1,loc=m,scale=sd/np.sqrt(len(x))))),p=float(ttest_1samp(x,0).pvalue))
def predictions(d,models):
    X=inputs(d);flat=X.reshape(-1,8);shape=X.shape[:-1]+(5,)
    out={name:predict(name,m,flat).reshape(shape) for name,m in models.items()}
    for design in ['biased','balanced','paired']:
        out[design+'_mlp']=np.mean([out[f'{design}_mlp_{s}'] for s in [21,22,23]],axis=0)
    out['paired_mlp_masked']=np.mean([out[f'paired_mlp_masked_{s}'] for s in [21,22,23]],axis=0)
    mirror=flat.copy();mirror[:,6]=abs(mirror[:,6])
    q=np.mean([predict(f'paired_mlp_{s}',models[f'paired_mlp_{s}'],mirror) for s in [21,22,23]],axis=0)
    q[flat[:,6]<0,1:3]*=-1;out['paired_mlp_reflection']=q.reshape(shape)
    # Exact-model candidate oracle is evaluator only.
    out['oracle']=target(d)
    return out
def goals(off):
    return np.array([.04,.08,.12]) if off==0 else -np.sign(off)*.1*np.array([.08,.16])
def main():
    models={p.stem:joblib.load(p) for p in sorted(R.glob('*.joblib'))}
    results=[];decisions=[];bounds=[];allpred={}
    for split in ['ID','shape_OOD','combined_OOD']:
        for i,d in enumerate(load(split),1):
            seed=int(d['seed']);Y=target(d);pred=predictions(d,models);idx=[np.argmin(abs(d['actions']-a)) for a in [.06,.10,.14]]
            allpred[str(seed)]=np.stack([pred[n] for n in pred])
            for j,off in enumerate(d['offsets']):
                gs=goals(off);k=0 if j==0 else 2;tol=.005 if j==0 else .003
                loss=abs(Y[:,j,:,k,None]-gs);orcl=loss.min(axis=1)
                regret=loss-orcl[:,None,:]
                for g in range(len(gs)):
                    lo=float(regret[:,:,g].mean(0).min())
                    bounds.append([seed,split,j,float(off),g,gs[g],lo,float(orcl[:,g].mean())])
                delta=Y[1,j,idx,:3]-Y[0,j,idx,:3]
                for name,q in pred.items():
                    diff=q[1,j,idx,:3]-q[0,j,idx,:3]
                    a=np.argmin(abs(q[:,j,:,k,None]-gs),axis=1)
                    wr=np.arange(2)[:,None];gr=np.arange(len(gs))[None,:]
                    actual=loss[wr,a,gr];oracle=orcl
                    for w in range(2):
                      for g in range(len(gs)):
                        ac=int(a[w,g]);decisions.append([seed,split,name,j,float(off),w,g,float(gs[g]),ac,float(actual[w,g]),float(oracle[w,g]),float(actual[w,g]-oracle[w,g]),int(actual[w,g]<=tol),float(Y[w,j,ac,3]),float(Y[w,j,ac,4])])
                    errors=np.mean(abs(q[:,j]-Y[:,j]),axis=(0,1))
                    results.append([seed,split,name,j,float(off),float(np.mean(abs(delta[:,2]))*1000),float(np.mean(abs(diff[:,2]))*1000),float(np.mean(abs(diff[:,2]-delta[:,2]))*1000),float(np.mean(np.linalg.norm(diff-delta,axis=-1))*1000),float(np.mean(np.linalg.norm(diff,axis=-1))*1000),*map(float,errors),float(actual.mean()*1000),float(oracle.mean()*1000),float((actual-oracle).mean()*1000),float((actual<=tol).mean()),float(Y[wr,j,a,3].mean()),float(Y[wr,j,a,4].mean())])
            if i%8==0:print(split,i,flush=True)
    names=list(pred);np.savez_compressed(ROOT/'predictions.npz',**allpred);(ROOT/'prediction_names.json').write_text(json.dumps(names,indent=2)+'\n')
    cols=['seed','split','model','offset_index','offset','true_yaw_contrast_mm','predicted_yaw_contrast_mm','yaw_contrast_error_mm','pose_contrast_error_mm','predicted_pose_contrast_mm','MAE_x_m','MAE_y_m','MAE_yaw_arc_m','MAE_work_J','MAE_peak_N','goal_error_mm','oracle_error_mm','regret_mm','success','work_J','peak_N']
    f=pd.DataFrame(results,columns=cols);f.to_csv(ROOT/'context_metrics.csv',index=False)
    d=pd.DataFrame(decisions,columns=['seed','split','model','offset_index','offset','width','goal_index','goal','action_index','error','oracle_error','regret','success','work','peak'])
    d.to_csv(ROOT/'decisions.csv',index=False)
    b=pd.DataFrame(bounds,columns=['seed','split','offset_index','offset','goal_index','goal','blind_lower_bound_m','oracle_m']);b.to_csv(ROOT/'blind_bounds.csv',index=False)
    means=f.groupby(['split','model','offset_index','offset'])[cols[5:]].mean().reset_index().to_dict(orient='records')
    contr={}
    for split in ['ID','shape_OOD','combined_OOD']:
      for j in range(5):
        k=f[(f.split==split)&(f.offset_index==j)].set_index(['model','seed'])
        for comparison in ['biased_mlp','balanced_mlp','paired_ridge','paired_trees','paired_slope','paired_mlp_masked']:
          x=k.loc[comparison,'yaw_contrast_error_mm']-k.loc['paired_mlp','yaw_contrast_error_mm']
          contr[f'{split}/{j}/{comparison}_minus_paired_mlp']=ci(x)
    # Paired lower bound statistics. Exact same observed calibration and hidden width implies common action.
    bound={}
    for (sp,j),g in b.groupby(['split','offset_index']):
        x=g.groupby('seed').blind_lower_bound_m.mean().to_numpy()*1000;bound[f'{sp}/{j}']=ci(x)
    (ROOT/'results.json').write_text(json.dumps({'means':means,'paired_contrasts':contr,'geometry_blind_bounds_mm':bound},indent=2,allow_nan=False)+'\n')
    print('primary',contr['ID/2/balanced_mlp_minus_paired_mlp'],flush=True)
if __name__=='__main__':main()
