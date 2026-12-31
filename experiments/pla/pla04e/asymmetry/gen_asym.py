import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from physics_asym import ROOT,model,initial,batch,N
sys.path.insert(0,str(ROOT.parent))
from generate import measured
P=json.loads((ROOT/'protocol.json').read_text())
def config(seed,split):
    rng=np.random.default_rng(seed);r=P['OOD' if split=='OOD' else 'ID']
    par=np.array([rng.uniform(*r[k]) for k in ['mass','friction','width','com_abs']])
    off=np.array(P['train_offsets'] if split=='train' else P['test_offsets'])
    act=np.linspace(0,P['max_target_m'],P['train_actions'] if split=='train' else P['test_actions'])
    return par,off,act
def yaw_obs(seed,cs):
    raw=.1*cs[[79,149,299],4];q=1e-5
    return np.round((np.round(raw/q)*q+np.random.default_rng(seed+900000).normal(size=3)*.0005)/q)*q
def gen(job):
    split,seed=job;path=ROOT/'data'/split/f'{seed}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return seed
    par,off,act=config(seed,split);ma,fr,wi,com=par;out=[]
    for sign in [-1,1]:
        m=model(ma,fr,wi,sign*com,0);s,w=initial(m);cs,ce,cw,cp=batch(m,s,w,[.06]);prior=measured(seed,cs[0],cw[0],cp[0]);yaw=yaw_obs(seed,cs[0]);ends=[];works=[];peaks=[]
        for o in off:
            m=model(ma,fr,wi,sign*com,o);st,wa=initial(m);q,e,wo,pe=batch(m,st,wa,act);ends.append(q[:,-1]);works.append(wo);peaks.append(pe)
        out.append((prior,yaw,cs[0],ce[0],cw[0],cp[0],np.array(ends),np.array(works),np.array(peaks)))
    names=['prior','yaw_obs','cal_state','cal_sensor','cal_work','cal_peak','query_end','query_work','query_peak']
    vals={n:np.stack([x[i] for x in out]) for i,n in enumerate(names)}
    np.savez_compressed(path,seed=seed,split=split,params=par,offsets=off,actions=act,**vals)
    return seed
def load(split):
    for path in sorted((ROOT/'data'/split).glob('*.npz')):
        with np.load(path,allow_pickle=False) as d:yield dict(d)
def target(d):
    q=d['query_end'];return np.stack([q[...,1],q[...,2],.1*q[...,4],d['query_work'],d['query_peak']],axis=-1)
def inputs(d):
    return np.array([np.r_[d['prior'][w],d['yaw_obs'][w],d['params'][2],o,a] for w in range(2) for o in d['offsets'] for a in d['actions']]).reshape(2,len(d['offsets']),len(d['actions']),11)
def goal_cost(y,g):
    return abs(y[...,0,None]-g)+abs(y[...,1,None])+abs(y[...,2,None])
GOALS=np.array([.04,.08,.12])
def qualify(split):
    ds=list(load(split));Y=np.stack([target(d) for d in ds]);err=goal_cost(Y,GOALS).min(axis=(2,3))
    alias=sum(np.array_equal(d['prior'][0],d['prior'][1]) for d in ds)
    true=np.array([d['cal_state'][:,-1,4] for d in ds]);obs=np.array([d['yaw_obs'][:,-1] for d in ds]);signs=np.array([-1,1])
    signtrue=(np.sign(true)==signs).all(1).mean();signobs=(np.sign(obs)==signs).mean()
    s=(err<=.010).mean(axis=(0,2))
    res={'split':split,'contexts':len(ds),'alias_pairs':int(alias),'true_opposite_sign_fraction':float(signtrue),'observed_yaw_sign_accuracy':float(signobs),'oracle_success_each_sign':s.tolist(),'mean_oracle_error_mm':float(err.mean()*1000),'qualification':bool(alias==len(ds) and signtrue==1 and signobs>=.95 and min(s)>=.90)}
    (ROOT/f'qualification_{split}.json').write_text(json.dumps(res,indent=2)+'\n');print(res,flush=True)
if __name__=='__main__':
    split=sys.argv[1];lo,hi=P['seed_ranges'][split]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,s in enumerate(pool.map(gen,[(split,k) for k in range(lo,hi)]),1):
            if i%8==0 or i==hi-lo:print(split,i,flush=True)
    qualify(split)
