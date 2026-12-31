import json,sys
from pathlib import Path
import numpy as np,pandas as pd,joblib
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from generate import ROOT,load,table,GOALS
from fit import rows,predict
from evaluate import bank_for,lookahead,expected,prior_for,posterior,costs,physical_row,SIG,W
import factorial
R=ROOT/'mask_repair';P=json.loads((R/'protocol.json').read_text())
def fit():
    train=list(load('train'));dev=list(load('development'));rec={}
    for q,label in [(False,'probe'),(True,'query')]:
        xs,ys=zip(*(rows(d,q) for d in train));X=np.concatenate(xs);Y=np.concatenate(ys);X[:,:2]=0.
        pipe=TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,64),random_state=45199,solver='adam',max_iter=50 if q else 250,batch_size=512 if q else 128,early_stopping=False,tol=0,n_iter_no_change=1000)),transformer=StandardScaler())
        pipe.fit(X,Y);yp=[];yt=[]
        for d in dev:
            _,y=rows(d,q);yt.append(y);yp.append(predict(pipe,np.zeros(2),q).reshape(y.shape))
        rmse=np.sqrt(np.mean((np.concatenate(yp)-np.concatenate(yt))**2,axis=0));m=pipe.regressor_.named_steps['mlpregressor']
        rec[label]=dict(rows=len(X),epochs=m.n_iter_,loss_curve=list(m.loss_curve_),dev_rmse=rmse.tolist())
        joblib.dump(pipe,R/f'{label}_mlp.joblib');print(label,rmse,flush=True)
    (R/'fit_receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
def gen(job):
    factorial.ROOT=R
    return factorial.generate(job)
def data():
    for path in sorted((R/'factorial_data').glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            d=dict(z);d['query_state']=d['query_end'][...,None,:];yield d
def eval():
    models={k:[joblib.load(rr/f'{label}_mlp.joblib') for label in ['probe','query']] for k,rr in [('original',ROOT),('mask',R)]}
    receipts={k:json.loads((rr/'fit_receipt.json').read_text()) for k,rr in [('original',ROOT),('mask',R)]}
    out=[];gate=[]
    for i,d in enumerate(data(),1):
        seed=int(d['seed']);cell=str(d['cell']);true=table(d);obs=true['obs']+np.random.default_rng(seed+190000).normal(size=true['obs'].shape)*SIG
        reach=(np.min(abs(true['x'][:,0,:,None]-GOALS),axis=1)<=.005)
        for c in range(4):gate.append([seed,cell,c,reach[c].mean()])
        for bank in ['original','mask']:
            di=dict(d);di['geometry']=d['geometry'] if bank=='original' else np.zeros(2)
            tab,code,sigma,_=bank_for(di,[],models[bank],'mlp',receipts[bank])
            for old in range(4):
                pr=prior_for(code,old);pp,ww,ent=lookahead(tab,code,sigma,pr,seed+old+700000)
                po=np.stack([np.stack([pr if p==0 else posterior(obs[c,p],tab['obs'][:,p],pr,sigma) for p in range(5)]) for c in range(4)])
                for gi,g in enumerate(GOALS):
                    C=costs(tab,g,.04);task=int(np.argmin(expected(C,pp,ww)))
                    for name,p in [('task',task),('task_blind',task),('fixed_weak',2),('no_probe',0),('entropy',int(np.argmin(ent)))]:
                        for c in range(4):
                            belief=pr if name=='task_blind' else po[c,p];a=int(np.argmin(belief@C[:,p]));prob=float(belief[c])
                            out.append([seed,cell,bank,name,old,c,gi,p,a,W[c^old],prob,-np.log(max(prob,1e-300)),*physical_row(true,c,p,a,g,.04)])
        if i%16==0:print('eval',i,flush=True)
    cols=['seed','cell','bank','policy','old','current','goal','probe','action','weight','posterior_true','log_score','loss','error','probe_work','query_work','peak','success','abstain','violation']
    f=pd.DataFrame(out,columns=cols);f.to_csv(R/'evaluation.csv',index=False);ga=pd.DataFrame(gate,columns=['seed','cell','regime','success']);ga.to_csv(R/'reach.csv',index=False)
    metrics=['loss','error','probe_work','query_work','success','abstain','violation','posterior_true','log_score'];f[metrics]=f[metrics].multiply(f.weight,axis=0)
    by=f.groupby(['bank','policy','seed','cell'])[metrics].sum()/12
    res=by.groupby(level=[0,1,3]).mean().reset_index().to_dict(orient='records')
    effects={};vectors={}
    for bank in ['original','mask']:
        for met in ['task_loss','observation_benefit']:
            v=by.loc[(bank,'task'),'loss'].unstack() if met=='task_loss' else (by.loc[(bank,'task_blind'),'loss']-by.loc[(bank,'task'),'loss']).unstack()
            for k,x in [('physics',((v['01']-v['00'])+(v['11']-v['10']))/2),('geometry',((v['10']-v['00'])+(v['11']-v['01']))/2),('interaction',v['11']-v['01']-v['10']+v['00'])]:
                vectors[(bank,met,k)]=x.to_numpy()*1000
    for met in ['task_loss','observation_benefit']:
      for k in ['physics','geometry','interaction']:
        vectors[('original_minus_mask',met,k)]=vectors[('original',met,k)]-vectors[('mask',met,k)]
    for k,x in vectors.items():
        sd=x.std(ddof=1);ci=[float(x.mean())]*2 if sd<1e-12 else list(t.interval(.95,len(x)-1,loc=x.mean(),scale=sd/np.sqrt(len(x))))
        effects['/'.join(k)]=dict(mean_mm=float(x.mean()),ci_mm=ci)
    (R/'results.json').write_text(json.dumps(dict(metrics=res,effects=effects,reach=ga.groupby(['cell','regime']).success.mean().reset_index().to_dict(orient='records')),indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='fit':fit()
    elif sys.argv[1]=='generate':
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i,k in enumerate(pool.map(gen,[(s,c) for s in range(*P['seeds']) for c in factorial.CELLS]),1):
                if i%16==0:print('generated',i,k,flush=True)
    else:eval()
