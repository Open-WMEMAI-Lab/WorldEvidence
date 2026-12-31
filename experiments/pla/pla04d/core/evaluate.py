"""Evaluate decision-theoretic baselines with hidden test mechanism and outcomes excluded from policy inputs."""
import csv,json,sys,math
import numpy as np
from scipy.special import logsumexp
from scipy.stats import t,ttest_1samp
import joblib
from generate import ROOT,P,load,table,PROBES,ACTIONS,GOALS
from fit import predict
SIG=np.array([.002,.002,.002,.002,1.5]); LAM=np.array(P['lambda_sensitivity']); W=np.array([.55,.20,.20,.05])
A=len(ACTIONS); Q=len(PROBES); NAMES=['stale','no_probe','fixed_weak','fixed_strong','entropy','task','robust','task_uniform','task_no_abstain']
def costs(tab,goal,lam):
    # particle x probe x (terminal action or abstain)
    risk=(np.maximum(tab['pp'][...,None],tab['peak'])>25)
    loss=np.abs(tab['x']-goal)+lam*(tab['pw'][...,None]+tab['w'])+.04*risk
    abort=.04+lam*tab['pw']+.04*(tab['pp']>25)+np.maximum(0,tab['px']-goal)
    return np.concatenate([loss,abort[...,None]],axis=-1)
def posterior(obs,pred,prior,sigma):
    l=np.log(np.maximum(prior,1e-300))-.5*np.sum(((obs[...,None,:]-pred)/sigma)**2,axis=-1)
    l-=logsumexp(l,axis=-1,keepdims=True)
    return np.exp(l)
def entropy(p,code):
    sz=np.stack([p[:,code==c].sum(axis=1) for c in range(4)],axis=1)
    return -np.sum(sz*np.log(np.maximum(sz,1e-300)),axis=1)
def prior_for(code,old,uniform=False):
    w=(np.ones(4)/4 if uniform else W)[code^old]
    return w/w.sum()
def bank_for(d,train,models,kind,fit):
    if kind=='exact':
        return table(d),np.arange(4),SIG,np.array([int(d['seed'])])
    if kind=='knn':
        # Known geometry, no actual hidden parameter values or outcomes.
        gs=np.stack([z['geometry'] for z in train]);dist=np.sum(((gs-d['geometry'])/np.array([.012,.006]))**2,axis=1);ix=np.argsort(dist,kind='stable')[:4]
        ts=[table(train[i]) for i in ix];tab={k:np.concatenate([z[k] for z in ts],axis=0) for k in ts[0]}
        return tab,np.tile(np.arange(4),4),np.sqrt(SIG**2+np.array([.003,.003,.003,.003,2])**2),np.array([int(train[i]['seed']) for i in ix])
    p=predict(models[0],d['geometry']);q=predict(models[1],d['geometry'],True)
    tab=dict(obs=p[...,:5],px=p[...,3],pw=p[...,5],pp=p[...,4],x=q[...,0],w=q[...,1],peak=q[...,2])
    return tab,np.arange(4),np.sqrt(SIG**2+np.array(fit['probe']['dev_rmse'][:5])**2),np.array([],dtype=int)

def lookahead(tab,code,sigma,prior,seed):
    out=[];weights=[];ent=[]
    rng=np.random.default_rng(seed)
    for p in range(Q):
        if p==0:
            post=prior[None,:];weight=np.ones(1)
        else:
            # 3 draws per candidate world, known random numbers, before observing true test response
            obs=np.repeat(tab['obs'][:,p,:],3,axis=0)+rng.standard_normal((len(code)*3,5))*sigma
            post=posterior(obs,tab['obs'][:,p],prior,sigma)
            weight=np.repeat(prior/3,3)
        out.append(post);weights.append(weight);ent.append(float(weight@entropy(post,code)))
    return out,weights,np.array(ent)

def expected(costs_,post,weight,no_abort=False):
    return np.array([float(w@np.min(pp@costs_[:,p,:A if no_abort else A+1],axis=1)) for p,(pp,w) in enumerate(zip(post,weight))])
def physical_row(tab,c,p,a,g,lam):
    pw=float(tab['pw'][c,p]);pp=float(tab['pp'][c,p]);px=float(tab['px'][c,p]);ab=a==A
    if ab:x=px;qw=0.;pk=pp;loss=.04+lam*pw+.04*(pk>25)+max(0,px-g)
    else:
        x=float(tab['x'][c,p,a]);qw=float(tab['w'][c,p,a]);pk=max(pp,float(tab['peak'][c,p,a]));loss=abs(x-g)+lam*(pw+qw)+.04*(pk>25)
    return loss,abs(x-g),pw,qw,pk,int(not ab and abs(x-g)<=P['success_tolerance_m']),int(ab),int(pk>25)

def evaluate_context(d,train,models,fit):
    seed=int(d['seed']);actual=table(d)
    obs=actual['obs']+np.random.default_rng(seed+190000).normal(size=actual['obs'].shape)*SIG
    rows=[]; banks={}
    for kind in ('exact','knn','mlp'):
        tab,code,sigma,bank_seeds=bank_for(d,train,models,kind,fit)
        banks[kind]=dict(seeds=bank_seeds.tolist(),sigma=sigma.tolist())
        for old in range(4):
            prior=prior_for(code,old);uni=prior_for(code,old,True)
            post,ww,ent=lookahead(tab,code,sigma,prior,seed+old+700000)
            pu,wu,_=lookahead(tab,code,sigma,uni,seed+old+700000)
            stale=(code==old).astype(float);stale/=stale.sum()
            # Cache real posterior vectors for each actual acquired observation.
            posts={False:np.stack([np.stack([prior if p==0 else posterior(obs[c,p],tab['obs'][:,p],prior,sigma) for p in range(Q)]) for c in range(4)]),
                   True:np.stack([np.stack([uni if p==0 else posterior(obs[c,p],tab['obs'][:,p],uni,sigma) for p in range(Q)]) for c in range(4)])}
            for gi,g in enumerate(GOALS):
              for li,lam in enumerate(LAM):
                C=costs(tab,g,lam)
                ev=expected(C,post,ww);eu=expected(C,pu,wu);en=expected(C,post,ww,True)
                selected={'stale':0,'no_probe':0,'fixed_weak':2,'fixed_strong':Q-1,'entropy':int(np.argmin(ent)),'task':int(np.argmin(ev)),'robust':0,'task_uniform':int(np.argmin(eu)),'task_no_abstain':int(np.argmin(en))}
                trueC=costs(actual,g,lam)
                for name,p in selected.items():
                  for c in range(4):
                    po=stale if name=='stale' else posts[name=='task_uniform'][c,p]
                    v=(C[:,p].max(axis=0) if name=='robust' else po@C[:,p])
                    a=int(np.argmin(v[:A] if name=='task_no_abstain' else v))
                    r=physical_row(actual,c,p,a,g,lam)
                    # Oracle cost: minimum over all probe/action pairs in the true world.
                    oracle=float(trueC[c].min())
                    prob=float(po[code==c].sum());pred=float(v[a])
                    rows.append([seed,str(d['split']),kind,name,old,c,gi,li,p,a,W[c^old],*r,oracle,prob,pred,float(ent[p]),float(ev[p])])
    return rows,banks,obs
HEADER=['seed','split','bank','policy','old','current','goal','lambda','probe','action','weight','loss','error','probe_work','query_work','peak','success','abstain','violation','oracle','posterior_true','predicted_loss','predicted_entropy','expected_cost']
def stats(rows):
    import pandas as pd
    f=pd.DataFrame(rows,columns=HEADER)
    metrics=['loss','error','probe_work','query_work','peak','success','abstain','violation','posterior_true','predicted_loss','oracle']
    f['probe_rate']=(f.probe!=0).astype(float);metrics+=['probe_rate']
    f['abs_calibration_error']=abs(f.predicted_loss-f.loss);metrics+=['abs_calibration_error']
    # Sum over four true worlds under prior, mean over old regime and goal; context remains unit.
    keys=['split','bank','policy','lambda','seed']
    z=f.copy();z[metrics]=z[metrics].multiply(z.weight,axis=0)
    by=z.groupby(keys,sort=True)[metrics].sum()/12
    out=by.groupby(level=[0,1,2,3]).mean().reset_index()
    report=dict(metrics=out.to_dict(orient='records'),contrasts={})
    for split in f.split.unique():
      for bank in f.bank.unique():
        a=by.loc[(split,bank,'entropy',2),'loss'];b=by.loc[(split,bank,'task',2),'loss'];d=(a-b).to_numpy()*1000
        ci=t.interval(.95,len(d)-1,loc=d.mean(),scale=d.std(ddof=1)/np.sqrt(len(d)))
        report['contrasts'][f'{split}/{bank}']=dict(n=len(d),mean_mm=float(d.mean()),ci_mm=list(map(float,ci)),p=float(ttest_1samp(d,0).pvalue),effect_ge_2mm=bool(d.mean()>=2))
    # Uniform change distribution sensitivity; same frozen decisions.
    un=f.groupby(keys)[metrics].mean().groupby(level=[0,1,2,3]).mean().reset_index()
    report['uniform_shift_metrics']=un.to_dict(orient='records')
    return report

if __name__=='__main__':
    train=list(load('train'));assert len(train)==64
    models=[joblib.load(ROOT/f'{k}_mlp.joblib') for k in ['probe','query']];fit=json.loads((ROOT/'fit_receipt.json').read_text())
    rows=[]; receipts={};observations={}
    for sp in ['test_ID','test_shift']:
      for i,d in enumerate(load(sp),1):
        r,b,o=evaluate_context(d,train,models,fit);rows.extend(r);receipts[str(int(d['seed']))]=b;observations[str(int(d['seed']))]=o
        if i%4==0:print(sp,i,len(rows),flush=True)
      assert i==32
    with open(ROOT/'evaluation.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(HEADER);w.writerows(rows)
    (ROOT/'bank_receipts.json').write_text(json.dumps(receipts,indent=2)+'\n')
    np.savez_compressed(ROOT/'observations.npz',**observations)
    s=stats(rows);(ROOT/'results.json').write_text(json.dumps(s,indent=2)+'\n')
    print(s['contrasts'],flush=True)
