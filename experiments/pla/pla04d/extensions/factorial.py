import json,sys,csv
import numpy as np,pandas as pd,joblib
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t
from contact import model,initial,batch,ROOT,N
from generate import P,PROBES,ACTIONS,GOALS,load,table
from evaluate import bank_for,lookahead,expected,prior_for,posterior,costs,physical_row,SIG,W
FP=json.loads((ROOT/'factorial_protocol.json').read_text())
CELLS=['00','01','10','11']
def cfg(seed,cell):
    rng=np.random.default_rng(seed);u=dict(zip(P['parameter_ranges']['train_ID'].keys(),rng.uniform(size=7)))
    # Exactly six configured fields; spare RNG draw is immaterial.
    v={}
    for k,x in u.items():
        shift=cell[0]=='1' if k in ['width','height'] else cell[1]=='1'
        lo,hi=P['parameter_ranges']['shift' if shift else 'train_ID'][k];v[k]=lo+(hi-lo)*x
    g=np.array([v['width'],v['height']]);p=np.array([[v['mass_low' if c<2 else 'mass_high'],v['friction_low' if c%2==0 else 'friction_high']] for c in range(4)])
    return g,p
def generate(job):
    seed,cell=job;path=ROOT/'factorial_data'/f'{seed}_{cell}.npz'
    g,pa=cfg(seed,cell);out=[]
    for mass,fr in pa:
        m=model(mass,fr,*g);s,w=initial(m);ps,ss,pw,pp=batch(m,s,w,PROBES)
        end=[];qw=[];qp=[]
        for p in range(5):
            st,se,wo,pe=batch(m,ps[p,-1],np.zeros(m.nv),ACTIONS)
            end.append(st[:,-1]);qw.append(wo);qp.append(pe)
        out.append((s,w,ps,ss,pw,pp,np.array(end),np.array(qw),np.array(qp)))
    names=['initial','warm','probe_state','probe_sensor','probe_work','probe_peak','query_end','query_work','query_peak']
    vals={n:np.stack([x[i] for x in out]) for i,n in enumerate(names)}
    np.savez_compressed(path,seed=seed,cell=cell,geometry=g,params=pa,**vals)
    return seed,cell
def getdata():
    for p in sorted((ROOT/'factorial_data').glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            d=dict(z);d['query_state']=d['query_end'][...,None,:];yield d
def eval():
    train=list(load('train'));models=[joblib.load(ROOT/f'{k}_mlp.joblib') for k in ['probe','query']];fit=json.loads((ROOT/'fit_receipt.json').read_text());rows=[];gates=[]
    for i,d in enumerate(getdata(),1):
        seed=int(d['seed']);cell=str(d['cell']);true=table(d);obs=true['obs']+np.random.default_rng(seed+190000).normal(size=true['obs'].shape)*SIG
        reach=(np.min(abs(true['x'][:,0,:,None]-GOALS),axis=1)<=.005)
        for c in range(4):
            gates.append([seed,cell,c,float(reach[c].mean())])
        for bank in ['exact','knn','mlp']:
            tab,code,sigma,_=bank_for(d,train,models,bank,fit)
            for old in range(4):
                pr=prior_for(code,old);pp,ww,ent=lookahead(tab,code,sigma,pr,seed+old+700000)
                po=np.stack([np.stack([pr if p==0 else posterior(obs[c,p],tab['obs'][:,p],pr,sigma) for p in range(5)]) for c in range(4)])
                for gi,g in enumerate(GOALS):
                    C=costs(tab,g,.04);ev=expected(C,pp,ww);task=int(np.argmin(ev));blind=np.einsum('i,ipa->pa',pr,C);bp,ba=np.unravel_index(np.argmin(blind),blind.shape)
                    for name,p in [('task',task),('task_blind',task),('fixed_weak',2),('no_probe',0),('entropy',int(np.argmin(ent))),('blind_best',int(bp))]:
                        for c in range(4):
                            belief=pr if name in ['task_blind','blind_best'] else po[c,p]
                            a=int(ba) if name=='blind_best' else int(np.argmin(belief@C[:,p]))
                            prob=float(belief[code==c].sum())
                            rows.append([seed,cell,bank,name,old,c,gi,p,a,W[c^old],prob,-np.log(max(prob,1e-300)),*physical_row(true,c,p,a,g,.04)])
        if i%16==0:print('evaluated',i,flush=True)
    cols=['seed','cell','bank','policy','old','current','goal','probe','action','weight','posterior_true','log_score','loss','error','probe_work','query_work','peak','success','abstain','violation']
    f=pd.DataFrame(rows,columns=cols);f.to_csv(ROOT/'factorial.csv',index=False)
    ga=pd.DataFrame(gates,columns=['seed','cell','regime','success']);ga.to_csv(ROOT/'factorial_reach.csv',index=False)
    metrics=['loss','error','probe_work','query_work','success','abstain','violation','posterior_true','log_score']
    f[metrics]=f[metrics].multiply(f.weight,axis=0);by=f.groupby(['bank','policy','seed','cell'])[metrics].sum()/12
    results=by.groupby(level=[0,1,3]).mean().reset_index().to_dict(orient='records');out={}
    for bank in ['exact','knn','mlp']:
        for met in ['task_loss','observation_benefit']:
            if met=='task_loss':v=by.loc[(bank,'task'),'loss'].unstack()
            else:v=(by.loc[(bank,'task_blind'),'loss']-by.loc[(bank,'task'),'loss']).unstack()
            vals={'physics':((v['01']-v['00'])+(v['11']-v['10']))/2,'geometry':((v['10']-v['00'])+(v['11']-v['01']))/2,'interaction':v['11']-v['01']-v['10']+v['00']}
            for k,x in vals.items():
                x=x.to_numpy()*1000;out[f'{bank}/{met}/{k}']={'mean_mm':float(x.mean()),'ci_mm':list(t.interval(.95,len(x)-1,loc=x.mean(),scale=x.std(ddof=1)/np.sqrt(len(x))))}
    summary=dict(metrics=results,effects=out,reach=ga.groupby(['cell','regime']).success.mean().reset_index().to_dict(orient='records'))
    (ROOT/'factorial_results.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    if sys.argv[1]=='generate':
        (ROOT/'factorial_data').mkdir(exist_ok=True);jobs=[(s,c) for s in range(*FP['seeds']) for c in CELLS]
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i,j in enumerate(pool.map(generate,jobs),1):
                if i%16==0:print('generated',i,j,flush=True)
    else:eval()
