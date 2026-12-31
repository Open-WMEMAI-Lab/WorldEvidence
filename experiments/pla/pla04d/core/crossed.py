import json
import numpy as np,pandas as pd,joblib
from scipy.stats import t,ttest_1samp
from generate import ROOT,load,table,GOALS
from evaluate import costs,bank_for,prior_for,physical_row,posterior,W,LAM
def main():
    f=pd.read_csv(ROOT/'evaluation.csv');f=f[(f.policy=='task')&(f.bank=='mlp')&(f['lambda']==2)]
    models=[joblib.load(ROOT/f'{k}_mlp.joblib') for k in ['probe','query']];fit=json.loads((ROOT/'fit_receipt.json').read_text())
    noise=np.load(ROOT/'observations.npz');out=[];lam=LAM[2]
    for sp in ['test_ID','test_shift']:
      for d in load(sp):
        seed=int(d['seed']);true=table(d);mlp,code,sig,_=bank_for(d,[],models,'mlp',fit);exact,_,esig,_=bank_for(d,[],models,'exact',fit);o=noise[str(seed)]
        for old in range(4):
          prior=prior_for(code,old)
          for gi,g in enumerate(GOALS):
            group=f[(f.seed==seed)&(f.old==old)&(f.goal==gi)]
            assert len(group)==4 and group.probe.nunique()==1
            p=int(group.probe.iloc[0]);C=costs(mlp,g,lam)[:,p];E=costs(exact,g,lam)[:,p]
            for c in range(4):
                L=prior if p==0 else posterior(o[c,p],mlp['obs'][:,p],prior,sig)
                X=prior if p==0 else posterior(o[c,p],exact['obs'][:,p],prior,esig)
                arms=[('learned_obs_learned_cost',L,C),('exact_obs_learned_cost',X,C),('learned_obs_exact_cost',L,E),('exact_obs_exact_cost',X,E),('no_update_learned_cost',prior,C),('no_update_exact_cost',prior,E)]
                for temp in [.25,.5,2.]:
                    po=prior if p==0 else posterior(o[c,p],mlp['obs'][:,p],prior,sig/np.sqrt(temp))
                    arms.append((f'temp_{temp}',po,C))
                for name,po,v in arms:
                    a=int(np.argmin(po@v));out.append([seed,sp,name,old,c,gi,p,a,W[c^old],float(po[c]),-np.log(max(po[c],1e-300)),*physical_row(true,c,p,a,g,lam)])
    cols=['seed','split','arm','old','current','goal','probe','action','weight','posterior_true','log_score','loss','error','probe_work','query_work','peak','success','abstain','violation']
    df=pd.DataFrame(out,columns=cols);df.to_csv(ROOT/'crossed.csv',index=False)
    metrics=['posterior_true','log_score','loss','error','probe_work','query_work','peak','success','abstain','violation']
    df[metrics]=df[metrics].multiply(df.weight,axis=0)
    by=df.groupby(['split','arm','seed'])[metrics].sum()/12
    res=by.groupby(level=[0,1]).mean().reset_index().to_dict(orient='records')
    contrasts={}
    for sp in df.split.unique():
      for arm in df.arm.unique():
        if arm=='learned_obs_learned_cost':continue
        c=(by.loc[(sp,'learned_obs_learned_cost'),'loss']-by.loc[(sp,arm),'loss']).to_numpy()*1000
        contrasts[sp+'/'+arm]={'improvement_mm':float(c.mean()),'ci_mm':list(t.interval(.95,len(c)-1,loc=c.mean(),scale=c.std(ddof=1)/np.sqrt(len(c)))),'p':float(ttest_1samp(c,0).pvalue)}
    (ROOT/'crossed_results.json').write_text(json.dumps(dict(metrics=res,contrasts=contrasts),indent=2)+'\n')
if __name__=='__main__':main()
