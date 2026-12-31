import json,sys
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from contact import ROOT,model,initial,batch,N
P=json.loads((ROOT/'protocol.json').read_text())
PROBES=np.array(P['probe_targets_m']);ACTIONS=np.linspace(0,P['query_max_m'],P['query_count']);GOALS=np.array(P['goals_m'])
def config(seed,split):
    r=np.random.default_rng(seed);b=P['parameter_ranges']['shift' if split=='test_shift' else 'train_ID']
    v={k:r.uniform(*z) for k,z in b.items()}
    g=np.array([v['width'],v['height']]);params=np.array([[v['mass_low' if c<2 else 'mass_high'],v['friction_low' if c%2==0 else 'friction_high']] for c in range(4)])
    return g,params
def gen(job):
    split,seed=job; path=ROOT/'data'/split/f'{seed}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return seed
    g,params=config(seed,split);out=[]
    for ma,fr in params:
        m=model(ma,fr,*g);s,w=initial(m)
        ps,ss,pw,pp=batch(m,s,w,PROBES)
        qq=[];qs=[];qw=[];qp=[]
        # counterfactual branch from each measured post-probe physical state
        for p in range(len(PROBES)):
            st,se,wo,pe=batch(m,ps[p,-1],np.zeros(m.nv),ACTIONS)
            qq.append(st[:,9::10]);qs.append(se[:,9::10]);qw.append(wo);qp.append(pe)
        out.append((s,w,ps,ss,pw,pp,np.array(qq),np.array(qs),np.array(qw),np.array(qp)))
    names=['initial','warm','probe_state','probe_sensor','probe_work','probe_peak','query_state','query_sensor','query_work','query_peak']
    vals={n:np.stack([x[i] for x in out]) for i,n in enumerate(names)}
    np.savez_compressed(path,seed=seed,split=split,geometry=g,params=params,probes=PROBES,actions=ACTIONS,**vals)
    return seed
def load(split):
    for path in sorted((ROOT/'data'/split).glob('*.npz')):
        with np.load(path,allow_pickle=False) as f:yield dict(f)
def features(d):
    return np.concatenate([d['probe_state'][:,:,[49,79,149,299],1],d['probe_peak'][...,None]],axis=-1)
def table(d):
    return dict(obs=features(d),px=d['probe_state'][:,:,-1,1],pw=d['probe_work'],pp=d['probe_peak'],x=d['query_state'][:,:,:,-1,1],w=d['query_work'],peak=d['query_peak'])
if __name__=='__main__':
    split=sys.argv[1];lo,hi=P[split+'_seeds'];jobs=[(split,s) for s in range(lo,hi)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i,s in enumerate(pool.map(gen,jobs),1):
            if i%8==0 or i==len(jobs):print(split,i,len(jobs),s,flush=True)
