"""Additional independent cumulative, recent-window, pooled RLS and privileged-source controls."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
PARENT=HERE.parents[1]
sys.path.insert(0,str(PARENT))
from physics import ACTIONS,features,outputs,make_model,start,switch,state
from native import macro
from replicate import P,SEQ,context,transition,track_score,terminal_score
COHORTS=P['evaluation']['cohorts']
ARMS=['stationary','recent4','pooled_rls','privileged_ridge']
def softmax(logp):
    w=np.exp(logp-logp.max());return w/w.sum()
def likelihood(x,y,w,scale):
    return np.clip(-.5*np.sum(((np.einsum('d,kdo->ko',x,w)-y)/scale)**2,axis=1),-30,0)
class Controller:
    def __init__(self,arm,w,pool,scale):
        self.arm=arm;self.w=w.copy();self.pool=pool.copy();self.scale=scale.copy()
        self.prob=np.ones(4)/4;self.logcum=np.zeros(4);self.window=deque(maxlen=4)
        self.cov=.2*np.eye(pool.shape[0]);self.n_updates=0
    def model(self,mode):
        if self.arm=='pooled_rls':return self.pool
        if self.arm=='privileged_ridge':return self.w[mode]
        return np.einsum('k,kdo->do',self.prob,self.w)
    def update(self,s,a,n):
        x=features(s,ACTIONS[a]);y=outputs(s,n)
        if self.arm=='pooled_rls':
            z=self.cov@x;gain=z/(.995+x@z)
            delta=np.outer(gain,y-x@self.pool)
            self.pool+=delta;self.cov=(self.cov-np.outer(gain,x@self.cov))/.995;self.n_updates+=1
            return float(np.linalg.norm(delta))
        if self.arm in ('stationary','recent4'):
            l=likelihood(x,y,self.w,self.scale)
            if self.arm=='stationary':self.logcum+=l;self.prob=softmax(self.logcum)
            else:self.window.append(l);self.prob=softmax(np.sum(self.window,axis=0))
        return 0.
def episode(job):
    out,seed,cohort,arm=job;out=Path(out);path=out/'episodes'/cohort/arm/f'{seed}.npz'
    if path.exists():return
    with np.load(PARENT/'run/weights.npz') as z:c=Controller(arm,z['bank'],z['pooled'],z['scale'])
    order,params,domain,initial,goals=context(seed,cohort)
    models=[make_model(p,domain) for p in params];m=models[SEQ[0]];d=start(m,initial)
    length=44 if cohort in ('tether_ood','compound_ood') else 28;pause=6 if cohort=='compound_ood' else 4
    stages=[];actions=[];traces=[];belief=[];updates=[]
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        violations=np.zeros(3,bool)
        for k in range(length):
            s=state(d)
            if k>=length-pause:
                a=0
                if k==length-pause:prepause=s.copy()
            else:
                mode=int(order[SEQ[j]]) if arm=='privileged_ridge' else -1
                pred=transition(np.broadcast_to(s,(17,4)),np.arange(17),c.model(mode))
                a=int(np.argmin(np.nan_to_num(track_score(s,pred,g),nan=1e12,posinf=1e12)))
            trace,risk=macro(m,d,a,True);n=state(d);violations|=risk
            upd=c.update(s,a,n)
            actions.append(a);traces.append(trace);belief.append(c.prob.copy());updates.append(upd)
        s=state(d);_,success=terminal_score(s,g);safe=success and not violations.any()
        stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violations,success,safe,np.linalg.norm(s[:2]-prepause[:2])])
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,initial=initial,params=params,order=order,goals=goals,stages=stages,actions=actions,traces=traces,belief=belief,updates=updates,final_pool=c.pool,update_count=c.n_updates,domain=domain,length=length,pause=pause)
    tmp.replace(path)
def get_rows(paths):
    vals=[]
    for p in paths:
        with np.load(p) as z:
            s=z['stages'];vals.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any(),s[:,1].mean(),s[:,8].mean()])
    return np.array(vals)
def paired(a,b):
    d=a-b;mu=d.mean(0);h=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d));return {'contexts':len(d),'mean':mu.tolist(),'ci95_low':(mu-h).tolist(),'ci95_high':(mu+h).tolist()}
def summary(out):
    results={}
    for cohort in COHORTS:
        v={};res={}
        for a in ARMS:
            paths=sorted((out/'episodes'/cohort/a).glob('*.npz'));assert len(paths)==12,(cohort,a,len(paths));v[a]=get_rows(paths)
            res[a]={'episodes':12,'mean':v[a].mean(0).tolist()}
        for a in ('pooled_tracker','markov_tracker','online_tracker'):
            paths=sorted((PARENT/'run/episodes'/cohort/a).glob('*.npz'));assert len(paths)==12,(cohort,a)
            v[a]=get_rows(paths)
            res[a]={'episodes':12,'mean':v[a].mean(0).tolist(),'source':'parent executed baseline'}
        for a,b in [('recent4','stationary'),('stationary','markov_tracker'),('recent4','markov_tracker'),('pooled_rls','pooled_tracker'),('privileged_ridge','markov_tracker')]:
            res[f'{a}_minus_{b}']=paired(v[a],v[b])
        results[cohort]=res
    d={'metric_order':['safe_stage','safe_episode','risk_any','mean_error_m','pause_drift_m'],'results':results};(out/'results.json').write_text(json.dumps(d,indent=2)+'\n');return d
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'run');p.add_argument('--workers',type=int,default=6);a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=True)
    t0=time.time();jobs=[(str(out),s,c,arm) for c in COHORTS for s in P['evaluation']['harder_seeds' if c=='compound_ood' else 'seeds'] for arm in ARMS]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,_ in enumerate(ex.map(episode,jobs,chunksize=1),1):
            if i%24==0:print(f'{i}/240 native episodes, {time.time()-t0:.1f}s',flush=True)
    print(json.dumps(summary(out),indent=2));print('Total seconds',time.time()-t0,flush=True)
if __name__=='__main__':main()
