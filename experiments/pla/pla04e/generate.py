import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from physics import model,initial,batch,DT,N
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
OFF=np.array([0,.012,.024,.032,-.024])
ACT=np.linspace(0,P['max_target_m'],P['query_action_count'])
TRAIN_ACT=ACT[::2]
def config(seed,split):
    rng=np.random.default_rng(seed);r=P['physical_ranges'][split if split in ['shape_OOD','combined_OOD'] else 'ID']
    p=np.array([rng.uniform(*r[k]) for k in ['mass','friction','low_width','high_width']])
    offs=np.array([0,rng.uniform(.018,.030)]) if split=='train' else OFF
    return p,offs,TRAIN_ACT if split=='train' else ACT
def measured(seed,pr_state,pr_work,pr_peak):
    # Quantized observed physical response, equal pair noise to isolate feature relevance.
    raw=np.r_[pr_state[[79,149,299],1],pr_work,pr_peak]
    quant=np.array([1e-5]*4+[1e-4]);sig=np.array([.0005,.0005,.0005,.001,.1])
    return np.round((np.round(raw/quant)*quant+np.random.default_rng(seed+800000).normal(size=5)*sig)/quant)*quant
def generate(job):
    split,seed=job;path=ROOT/'data'/split/f'{seed}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return seed
    params,offs,act=config(seed,split);mass,fr,w0,w1=params
    out=[]
    for width in [w0,w1]:
        m=model(mass,fr,width,0);s,w=initial(m)
        cs,ce,cw,cp=batch(m,s,w,[.06]);prior=measured(seed,cs[0],cw[0],cp[0])
        qs=[];qe=[];qw=[];qp=[];ini=[];warm=[]
        for off in offs:
            m=model(mass,fr,width,off);s,w=initial(m);st,se,wo,pe=batch(m,s,w,act)
            qs.append(st[:,29::30]);qe.append(se[:,29::30]);qw.append(wo);qp.append(pe);ini.append(s);warm.append(w)
        out.append((prior,cs[0],ce[0],cw[0],cp[0],np.array(qs),np.array(qe),np.array(qw),np.array(qp),np.array(ini),np.array(warm)))
    names=['prior','cal_state','cal_sensor','cal_work','cal_peak','query_state','query_sensor','query_work','query_peak','initial','warm']
    vals={n:np.stack([x[i] for x in out]) for i,n in enumerate(names)}
    np.savez_compressed(path,seed=seed,split=split,params=params,offsets=offs,actions=act,**vals)
    return seed
def load(split):
    for p in sorted((ROOT/'data'/split).glob('*.npz')):
        with np.load(p,allow_pickle=False) as z:yield dict(z)
def target(d):
    a=d['query_state'][...,-1,:]
    return np.stack([a[...,1],a[...,2],.1*a[...,4],d['query_work'],d['query_peak']],axis=-1)
def inputs(d):
    return np.array([np.r_[d['prior'][w],d['params'][2+w],off,a] for w in range(2) for off in d['offsets'] for a in d['actions']]).reshape(2,len(d['offsets']),len(d['actions']),8)
if __name__=='__main__':
    split=sys.argv[1];lo,hi=P['seed_ranges'][split]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,s in enumerate(pool.map(generate,[(split,k) for k in range(lo,hi)]),1):
            if i%8==0 or i==hi-lo:print(split,i,hi-lo,s,flush=True)
