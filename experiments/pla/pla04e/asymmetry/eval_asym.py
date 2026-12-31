import json
import numpy as np,pandas as pd,joblib
from scipy.stats import t,ttest_1samp
from gen_asym import ROOT,load,inputs,target,GOALS,goal_cost
from fit_asym import predict
def ci(x):
    x=np.asarray(x);m=x.mean();sd=x.std(ddof=1)
    return dict(n=len(x),mean=float(m),ci=[float(m),float(m)] if sd<1e-14 else list(map(float,t.interval(.95,len(x)-1,loc=m,scale=sd/np.sqrt(len(x))))),p=None if sd<1e-14 else float(ttest_1samp(x,0).pvalue))
def preds(d,models,old):
    X=inputs(d);flat=X.reshape(-1,11);shape=X.shape[:-1]+(5,)
    out={n:predict(n,m,flat).reshape(shape) for n,m in models.items()}
    for k in ['blind','angular']:
        out[k+'_mlp']=np.mean([out[f'{k}_mlp_{s}'] for s in [31,32,33]],axis=0)
    reflected=flat.copy();reflected[:,5:8]*=-1;reflected[:,9]*=-1
    q=np.mean([predict(f'angular_mlp_{s}',models[f'angular_mlp_{s}'],reflected) for s in [31,32,33]],axis=0);q[:,1:3]*=-1
    out['angular_joint_reflection']=(out['angular_mlp']+q.reshape(shape))/2
    oldx=np.c_[flat[:,:5],flat[:,8:]]
    out['symmetric_transfer']=np.mean([m.predict(oldx) for m in old],axis=0).reshape(shape)
    xr=oldx.copy();xr[:,6]=abs(xr[:,6]);pr=np.mean([m.predict(xr) for m in old],axis=0);pr[oldx[:,6]<0,1:3]*=-1
    out['symmetric_action_reflection']=pr.reshape(shape)
    out['oracle']=target(d)
    return out
def main():
    models={p.stem:joblib.load(p) for p in sorted((ROOT/'models').glob('*.joblib'))};old=[joblib.load(ROOT.parent/'models'/f'paired_mlp_{s}.joblib') for s in [21,22,23]]
    rows=[];met=[];bounds=[];allpred={}
    for sp in ['ID','OOD']:
        for i,d in enumerate(load(sp),1):
            seed=int(d['seed']);Y=target(d);p=preds(d,models,old);allpred[str(seed)]=np.stack(list(p.values()))
            true=goal_cost(Y,GOALS).reshape(2,-1,3);oracle=true.min(1);regret=true-oracle[:,None,:];bound=regret.mean(0).min(0)
            for gi,g in enumerate(GOALS):bounds.append([seed,sp,gi,g,bound[gi],oracle[:,gi].mean()])
            for name,q in p.items():
                z=goal_cost(q,GOALS).reshape(2,-1,3);a=z.argmin(1);w=np.arange(2)[:,None];gi=np.arange(3)[None,:]
                err=true[w,a,gi];reg=err-oracle;oo,aa=np.unravel_index(a,(len(d['offsets']),len(d['actions'])))
                for c in range(2):
                  for g in range(3):
                    rows.append([seed,sp,name,c,g,int(oo[c,g]),int(aa[c,g]),float(err[c,g]),float(oracle[c,g]),float(reg[c,g]),int(err[c,g]<=.010),float(Y[c,oo[c,g],aa[c,g],3]),float(Y[c,oo[c,g],aa[c,g],4])])
                mae=np.mean(abs(q-Y),axis=(0,1,2))
                met.append([seed,sp,name,float(err.mean()*1000),float(reg.mean()*1000),float((err<=.010).mean()),*mae])
            if i%8==0:print(sp,i,flush=True)
    names=list(p);np.savez_compressed(ROOT/'predictions.npz',**allpred);(ROOT/'prediction_names.json').write_text(json.dumps(names,indent=2)+'\n')
    d=pd.DataFrame(rows,columns=['seed','split','model','hidden','goal_index','offset_index','action_index','error','oracle','regret','success','work','peak']);d.to_csv(ROOT/'decisions.csv',index=False)
    m=pd.DataFrame(met,columns=['seed','split','model','error_mm','regret_mm','success','x_MAE','y_MAE','yaw_arc_MAE','work_MAE','peak_MAE']);m.to_csv(ROOT/'context_metrics.csv',index=False)
    b=pd.DataFrame(bounds,columns=['seed','split','goal_index','goal','blind_bound_m','oracle_m']);b.to_csv(ROOT/'bounds.csv',index=False)
    results=m.groupby(['split','model'])[list(m.columns)[3:]].mean().reset_index().to_dict(orient='records')
    contrasts={};lower={}
    for sp in ['ID','OOD']:
        k=m[m.split==sp].set_index(['model','seed']);a=k.loc['blind_mlp','regret_mm']-k.loc['angular_mlp','regret_mm'];contrasts[sp]=ci(a.to_numpy())
        lower[sp]=ci(b[b.split==sp].groupby('seed').blind_bound_m.mean().to_numpy()*1000)
    (ROOT/'results.json').write_text(json.dumps(dict(metrics=results,contrasts=contrasts,lower_bounds_mm=lower),indent=2,allow_nan=False)+'\n')
    print(contrasts,flush=True)
if __name__=='__main__':main()
