import json,csv
import numpy as np,pandas as pd,joblib
from scipy.stats import t,ttest_1samp
from generate import ROOT,load,table,GOALS
from evaluate import costs,bank_for,prior_for,physical_row,W,LAM
def main():
    f=pd.read_csv(ROOT/'evaluation.csv');f=f[(f.policy=='task') & (f['lambda']==2)]
    train=list(load('train'));models=[joblib.load(ROOT/f'{k}_mlp.joblib') for k in ['probe','query']];fit=json.loads((ROOT/'fit_receipt.json').read_text())
    out=[];lam=LAM[2]
    for sp in ['test_ID','test_shift']:
      for d in load(sp):
        seed=int(d['seed']);actual=table(d)
        for bank in ['exact','knn','mlp']:
          tab,code,_,_=bank_for(d,train,models,bank,fit)
          group=f[(f.seed==seed)&(f.bank==bank)]
          for old in range(4):
            prior=prior_for(code,old)
            for gi,g in enumerate(GOALS):
              s=group[(group.old==old)&(group.goal==gi)]
              assert len(s)==4 and s.probe.nunique()==1
              p=int(s.probe.iloc[0]);expected=np.einsum('i,ipa->pa',prior,costs(tab,g,lam))
              pbest,abest=np.unravel_index(np.argmin(expected),expected.shape)
              a=int(np.argmin(expected[p]))
              for c in range(4):
                for label,pp,aa in [('task_blind',p,a),('blind_best',int(pbest),int(abest))]:
                  out.append([seed,sp,bank,label,old,c,gi,pp,aa,W[c^old],*physical_row(actual,c,pp,aa,g,lam)])
    columns=['seed','split','bank','policy','old','current','goal','probe','action','weight','loss','error','probe_work','query_work','peak','success','abstain','violation']
    df=pd.DataFrame(out,columns=columns);df.to_csv(ROOT/'blind.csv',index=False)
    allf=pd.concat([df,f[df.columns]],ignore_index=True)
    metrics=['loss','error','probe_work','query_work','success','abstain','violation']
    allf[metrics]=allf[metrics].multiply(allf.weight,axis=0)
    by=allf.groupby(['split','bank','policy','seed'])[metrics].sum()/12
    summ=by.groupby(level=[0,1,2]).mean().reset_index().to_dict(orient='records');contr={}
    for sp in allf.split.unique():
      for bank in allf.bank.unique():
        d=(by.loc[(sp,bank,'task_blind'),'loss']-by.loc[(sp,bank,'task'),'loss']).to_numpy()*1000
        contr[sp+'/'+bank]={'mean_mm':float(d.mean()),'ci_mm':list(t.interval(.95,len(d)-1,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(len(d)))),'p':float(ttest_1samp(d,0).pvalue)}
    (ROOT/'blind_results.json').write_text(json.dumps(dict(metrics=summ,contrasts=contr),indent=2)+'\n')
    print(contr,flush=True)
if __name__=='__main__':main()
