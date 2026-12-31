from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import argparse, copy, hashlib, itertools, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
from physics import MODES, ACTIONS, make_model, start, switch, features, outputs, state, risk_trace
from native import macro
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
ALL_PAIRS=np.array(list(itertools.product(range(17),repeat=2)),dtype=int)
SEQ=np.array(P['evaluation']['mode_schedule'])
ARMS=P['arms']
COHORTS=P['evaluation']['cohorts']
def collect(seed,n):
    rng=np.random.default_rng(seed); xs=[]; ys=[]; modes=[]; trace=[]
    for k,params in enumerate(MODES):
        m=make_model(params)
        for _ in range(n):
            initial=np.array([rng.choice([-1,1])*rng.uniform(.13,.32),rng.uniform(-.18,.18)])
            d=start(m,initial)
            for a in rng.integers(0,17,20):
                s=state(d); q,_=macro(m,d,int(a),True); nxt=state(d)
                xs.append(features(s,ACTIONS[a]));ys.append(outputs(s,nxt));modes.append(k);trace.append(q)
    return dict(x=np.array(xs),y=np.array(ys),mode=np.array(modes),trace=np.array(trace))
def fit_ridge(x,y):
    return np.linalg.solve(x.T@x+.03*np.eye(x.shape[1]),x.T@y)
def train(out):
    data=collect(P['train']['seed'],120);dev=collect(P['development']['seed'],30)
    w=np.stack([fit_ridge(data['x'][data['mode']==i],data['y'][data['mode']==i]) for i in range(4)])
    pooled=fit_ridge(data['x'],data['y']);res=dev['x']@pooled-dev['y']
    scales=[]
    for k in range(4):
        take=dev['mode']==k;r=dev['x'][take]@w[k]-dev['y'][take]
        scales.append(np.maximum(np.sqrt(np.mean(r*r,axis=0)),[.005,.005,.05,.05]))
    np.savez_compressed(out/'train.npz',**data);np.savez_compressed(out/'development.npz',**dev)
    np.savez(out/'weights.npz',bank=w,pooled=pooled,scale=scales)
    return w,pooled,np.array(scales)
def regime(rng,cohort):
    order=rng.permutation(4)
    params=MODES[order].copy()
    dom='box'
    if cohort in ('parameter_ood','tether_ood','compound_ood'):
        lo,hi=([1.22,.85,1.5],[1.42,1.05,2.0]) if cohort!='compound_ood' else ([1.43,.72,2.01],[1.65,.84,2.4])
        params*=rng.uniform(lo,hi,(4,3));params[:,1]=np.minimum(params[:,1],2.1/(params[:,0]*9.81))
        dom='cylinder' if cohort=='parameter_ood' else 'tether'
    return order,params,dom
def context(seed,cohort):
    rng=np.random.default_rng(seed);order,params,domain=regime(rng,cohort)
    init=np.array([rng.choice([-1,1])*.25,rng.choice([-1,1])*.16])
    dx=np.array([-np.sign(init[0])*.12,0.]);dy=np.array([0.,-np.sign(init[1])*.10])
    goals=np.stack([init+dx,init+dx+dy,init+dy,init,init+dy,init+dx+dy,init+dx,init])
    return order,params,domain,init,goals
def state_risk(s):
    p=s[...,:2];v=s[...,2:]
    return ((abs(p[...,0])<.042)&(abs(p[...,1])<.065))|(abs(p[...,0])>.5)|(abs(p[...,1])>.29)|(np.linalg.norm(v,axis=-1)>.75)|(~np.all(np.isfinite(s),axis=-1))
def transition(s,a,w):
    yy=features(s,ACTIONS[a])@w
    return np.concatenate([s[...,:2]+yy[...,:2],yy[...,2:]],axis=-1)
def target_velocity(s,g):
    delta=g-s[:2];v=delta/.24
    return v*min(1.,.44/max(np.linalg.norm(v),1e-8))
def track_score(s,nexts,g):
    return np.linalg.norm(nexts[:,2:]-target_velocity(s,g),axis=1)+.4*np.linalg.norm(nexts[:,:2]-g,axis=1)+5*state_risk(nexts)
def terminal_score(s,g):
    er=np.linalg.norm(s[...,:2]-g,axis=-1);v=np.linalg.norm(s[...,2:],axis=-1)
    return er+.12*v, (er<=.055)&(v<=.14)
def native_tracker(m,d,g):
    s=state(d);nexts=[]
    for a in range(17):
        q=copy.copy(d);_,risk=macro(m,q,a);nexts.append(state(q))
    return int(np.argmin(track_score(s,np.array(nexts),g)))
def exact_anticipate(m,d,g,pause):
    best=None
    for a in range(17):
        d1=copy.copy(d);_,r1=macro(m,d1,a)
        for b in range(17):
            d2=copy.copy(d1);_,r2=macro(m,d2,b);risk=np.any(r1|r2)
            for _ in range(pause):
                _,r=macro(m,d2,0);risk|=r.any()
            st=state(d2);score,success=terminal_score(st,g)
            key=(bool(risk),not bool(success),float(score),a,b)
            if best is None or key<best[0]:best=(key,a,b,st)
    return best[1:3],best[3],not best[0][0] and not best[0][1]
def learned_anticipate(s,w,g,pause):
    states=np.broadcast_to(s,(289,4)).copy();risk=np.zeros(289,bool)
    for a in [ALL_PAIRS[:,0],ALL_PAIRS[:,1]]+[np.zeros(289,int)]*pause:
        nxt=transition(states,a,w);risk|=state_risk(nxt)|state_risk(.5*(states+nxt));states=nxt
    score,ok=terminal_score(states,g)
    score=np.nan_to_num(score,nan=1e9,posinf=1e9,neginf=1e9)
    idx=np.lexsort((np.arange(289),score,~ok,risk))[0]
    return tuple(ALL_PAIRS[idx])
class History:
    def __init__(self,w,pool,scale):
        self.weights=w.copy();self.pool=pool.copy();self.scale=scale.copy();self.prob=np.ones(4)/4
        self.cov=np.repeat((.2*np.eye(w.shape[1]))[None],4,axis=0)
    def update(self,s,a,nxt,online):
        x=features(s,ACTIONS[a]);y=outputs(s,nxt)
        lik=-.5*np.sum(((np.einsum('d,kdo->ko',x,self.weights)-y)/self.scale)**2,axis=1)
        prob=.94*self.prob+.06/4;log=np.log(prob)+np.clip(lik,-30,0)
        self.prob=np.exp(log-log.max());self.prob/=self.prob.sum()
        if online:
            for k in range(4):
                c=self.cov[k];z=c@x;responsibility=self.prob[k]
                gain=responsibility*z/(.995+responsibility*x@z)
                self.weights[k]+=np.outer(gain,y-x@self.weights[k]);self.cov[k]=(c-np.outer(gain,x@c))/.995
    def model(self,arm,cue):
        if arm=='cue_tracker':return self.weights[cue]
        if arm=='pooled_tracker':return self.pool
        return np.einsum('k,kdo->do',self.prob,self.weights)
def run_one(job):
    out,seed,cohort,arm=job;out=Path(out);path=out/'episodes'/cohort/arm/f'{seed}.npz'
    if path.exists():return seed,cohort,arm
    weights=np.load(out/'weights.npz');h=History(weights['bank'],weights['pooled'],weights['scale'])
    order,params,domain,init,goals=context(seed,cohort)
    models=[make_model(p,domain) for p in params]
    m=models[SEQ[0]];d=start(m,init)
    length=44 if 'tether' in cohort or cohort=='compound_ood' else 28
    pause=6 if cohort=='compound_ood' else 4
    trajectories=[];actions=[];stages=[];anticipation=[];prob=[];queue=[]
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        violation=np.zeros(3,bool);prepause=None
        for k in range(length):
            s=state(d);cue=int(order[SEQ[j]])
            if cohort=='cue_shift':cue=(cue+1)%4
            if k>=length-pause:
                a=0
                if k==length-pause:prepause=s.copy()
            elif arm.endswith('anticipation') and k==length-pause-2:
                if arm.startswith('exact'):
                    pair,expected,feasible=exact_anticipate(m,d,g,pause);anticipation.append(np.r_[j,expected,feasible])
                else:pair=learned_anticipate(s,h.model(arm,cue),g,pause)
                a=pair[0];queue=[pair[1]]
            elif queue:a=queue.pop(0)
            elif arm.startswith('exact'):a=native_tracker(m,d,g)
            else:
                w=h.model(arm,cue);pred=transition(np.broadcast_to(s,(17,4)),np.arange(17),w)
                a=int(np.argmin(np.nan_to_num(track_score(s,pred,g),nan=1e9,posinf=1e9)))
            tr,risk=macro(m,d,int(a),True);nxt=state(d)
            violation|=risk;trajectories.append(tr);actions.append(a);prob.append(h.prob.copy())
            if not arm.startswith('exact'):h.update(s,a,nxt,arm.startswith('online'))
        s=state(d);cost,success=terminal_score(s,g)
        safe=success and not violation.any()
        stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violation,success,safe,np.linalg.norm(s[:2]-prepause[:2])])
        if arm=='exact_anticipation':
            assert np.array_equal(s,anticipation[-1][1:5])
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,initial=init,params=params,order=order,goals=goals,stages=stages,actions=actions,traces=trajectories,belief=prob,anticipation=anticipation,domain=domain,length=length,pause=pause)
    tmp.replace(path)
    return seed,cohort,arm
def summarize(out):
    results={};arrays={}
    for cohort in COHORTS:
        results[cohort]={}
        for arm in ARMS:
            paths=sorted((out/'episodes'/cohort/arm).glob('*.npz'));rows=[]
            for p in paths:
                with np.load(p) as z:
                    s=z['stages'];rows.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any(),s[:,1].mean(),s[:,8].mean()])
            if rows:
                x=np.array(rows);arrays[(cohort,arm)]=x;results[cohort][arm]={'episodes':len(x),'safe_stage':x[:,0].mean(),'safe_episode':x[:,1].mean(),'risk_any':x[:,2].mean(),'mean_error_m':x[:,3].mean(),'pause_drift_m':x[:,4].mean()}
        for a,b in [('exact_anticipation','exact_tracker'),('online_anticipation','online_tracker'),('markov_tracker','cue_tracker')]:
            if (cohort,a) in arrays and (cohort,b) in arrays and len(arrays[cohort,a])==len(arrays[cohort,b]):
                d=arrays[cohort,a]-arrays[cohort,b];mu=d.mean(0);ci=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d))
                results[cohort][a+'_minus_'+b]={'metrics':['safe_stage','safe_episode','risk_any','mean_error_m','pause_drift_m'],'mean':mu.tolist(),'ci95_low':(mu-ci).tolist(),'ci95_high':(mu+ci).tolist()}
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n');return results
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=8);q=p.parse_args()
    out=q.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if not (out/'weights.npz').exists():
        start_time=time.time();train(out);print('Training and holdout data locked',time.time()-start_time,flush=True)
    jobs=[(str(out),seed,c,a) for c in COHORTS for seed in P['evaluation']['harder_seeds' if c=='compound_ood' else 'seeds'] for a in ARMS]
    t0=time.time()
    with ProcessPoolExecutor(max_workers=q.workers) as ex:
        for i,r in enumerate(ex.map(run_one,jobs,chunksize=1),1):
            if not i%12:print(f'{i}/{len(jobs)} episodes verified at execution, {time.time()-t0:.1f}s',flush=True)
    print(json.dumps(summarize(out),indent=2),flush=True)
if __name__=='__main__':main()

