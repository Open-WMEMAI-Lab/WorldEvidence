from __future__ import annotations
import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import argparse, json, copy, time
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import t
from physics import ACTIONS,make_model,start,switch,state,DT,STEPS,MACRO
from native import macro
from replicate import History,context,SEQ,track_score,terminal_score,state_risk,transition,learned_anticipate,ALL_PAIRS
P=json.loads((ROOT/'protocol.json').read_text())
def regressors(s,a,n):
    vb=(n[...,0:2]-s[...,0:2])/MACRO
    vnorm=np.linalg.norm(vb,axis=-1,keepdims=True)
    unit=vb/np.maximum(vnorm,.025)
    p=.5*(s[...,0:2]+n[...,0:2])
    x=np.stack([a,-unit,-vb,-p],axis=-1)
    y=(n[...,2:]-s[...,2:])/MACRO
    return x.reshape(-1,2,4),y.reshape(-1,2),vnorm.ravel()
def fit_prior():
    with np.load(ROOT.parent/'run/train.npz') as z:
        s=z['x'][:,1:5];a=z['x'][:,5:7];n=np.c_[s[:,:2]+z['y'][:,:2],z['y'][:,2:]]
    x,y,speed=regressors(s,a,n);take=speed>.015
    return lsq_linear(x[take].reshape(-1,4),y[take].ravel(),bounds=([.4,0,0,0],[4.,8.,6.,10.])).x
class Identifier:
    def __init__(self,prior):
        self.prior=prior;self.theta=prior.copy();self.data=deque(maxlen=24)
    def update(self,s,a,n):
        x,y,vel=regressors(s[None],ACTIONS[a][None],n[None])
        if vel[0]>.015:
            self.data.append((x[0],y[0]))
        if len(self.data)>=4:
            x=np.stack([row[0] for row in self.data]);y=np.stack([row[1] for row in self.data])
            weight=.93**np.arange(len(x)-1,-1,-1)
            x=(x*np.sqrt(weight)[:,None,None]).reshape(-1,4);y=(y*np.sqrt(weight)[:,None]).ravel()
            ridge=np.diag([.8,.25,.10,.05])
            self.theta=lsq_linear(np.vstack((x,ridge)),np.r_[y,ridge@self.prior],bounds=([.40,0,0,0],[4.,8.,6.,10.]),max_iter=30).x
    def predict(self,states,a):
        states=np.asarray(states);p=states[...,:2].copy();v=states[...,2:].copy();u=ACTIONS[a]
        inv,fric,damp,spring=self.theta
        violation=np.zeros(p.shape[:-1],bool)
        for _ in range(STEPS):
            v=v+DT*(inv*u-damp*v-spring*p)
            norm=np.linalg.norm(v,axis=-1,keepdims=True);v*=np.maximum(0.,1.-DT*fric/np.maximum(norm,1e-12))
            p=p+DT*v
            violation|=state_risk(np.concatenate((p,v),axis=-1))
        return np.concatenate((p,v),axis=-1),violation
    def anticipate(self,s,g,pause):
        states=np.broadcast_to(s,(289,4)).copy();risk=np.zeros(289,bool)
        for a in [ALL_PAIRS[:,0],ALL_PAIRS[:,1]]+[np.zeros(289,int)]*pause:
            states,r=self.predict(states,a);risk|=r
        score,ok=terminal_score(states,g);idx=np.lexsort((np.arange(289),score,~ok,risk))[0]
        return tuple(ALL_PAIRS[idx])
def execute(q):
    out,seed,cohort,arm,prior=q;out=Path(out)
    path=out/'episodes'/cohort/arm/f'{seed}.npz'
    if path.exists():return seed,cohort,arm
    z=np.load(ROOT.parent/'run/weights.npz');h=History(z['bank'],z['pooled'],z['scale']);ide=Identifier(prior)
    order,params,dom,init,goals=context(seed,cohort);models=[make_model(p,dom) for p in params]
    m=models[SEQ[0]];d=start(m,init);length=44;pause=6 if cohort=='compound_ood' else 4
    alltr=[];allact=[];stages=[];theta=[];queue=[]
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        violation=np.zeros(3,bool)
        for k in range(length):
            s=state(d)
            if k>=length-pause:
                a=0
                if k==length-pause: pre=s.copy()
            elif (arm.endswith('anticipation') or arm=='identified_offset') and k==length-pause-2:
                pair=ide.anticipate(s,g,pause) if arm.startswith('identified') else learned_anticipate(s,h.model('online_tracker',0),g,pause)
                a=pair[0];queue=[pair[1]]
            elif queue:a=queue.pop(0)
            elif arm.startswith('identified'):
                pred,risk=ide.predict(np.broadcast_to(s,(17,4)),np.arange(17))
                target=g
                if arm=='identified_offset' and k>=length-pause-12:
                    nominal=np.r_[g,[0.,0.]]
                    predicted=nominal.copy()
                    for _ in range(pause):predicted,_=ide.predict(predicted,0)
                    drift=predicted[:2]-g
                    bound=.075
                    drift=drift*min(1.,bound/max(np.linalg.norm(drift),1e-8))
                    target=np.clip(g-drift,[-.46,-.25],[.46,.25])
                a=int(np.argmin(track_score(s,pred,target)+5*risk))
            else:
                w=h.model('online_tracker',0);pred=transition(np.broadcast_to(s,(17,4)),np.arange(17),w)
                a=int(np.argmin(np.nan_to_num(track_score(s,pred,g),nan=1e9,posinf=1e9)))
            tr,r=macro(m,d,int(a),True);nxt=state(d);violation|=r;alltr.append(tr);allact.append(a);theta.append(ide.theta.copy())
            if arm.startswith('identified'):ide.update(s,a,nxt)
            else:h.update(s,a,nxt,True)
        s=state(d);_,success=terminal_score(s,g)
        stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violation,success,success and not violation.any(),np.linalg.norm(s[:2]-pre[:2])])
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,initial=init,params=params,order=order,goals=goals,stages=stages,actions=allact,traces=alltr,theta=theta,domain=dom,length=length,pause=pause)
    return seed,cohort,arm
def summary(out,seeds):
    raw={};rows={}
    for c in P['conditions']:
        raw[c]={};rows[c]={}
        for a in P['arms']:
            states=[]
            for seed in seeds:
                with np.load(out/'episodes'/c/a/f'{seed}.npz') as z:
                    s=z['stages'];states.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any(),s[:,1].mean(),s[:,8].mean()])
            x=np.array(states);rows[c][a]=x;raw[c][a]={'episodes':len(x),'metric_means':x.mean(0).tolist()}
        for a,b in [('identified_tracker','online_tracker'),('identified_anticipation','online_anticipation'),('identified_anticipation','identified_tracker')]:
            d=rows[c][a]-rows[c][b];mu=d.mean(0);ci=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d))
            raw[c][a+'_minus_'+b]={'mean':mu.tolist(),'ci95_low':(mu-ci).tolist(),'ci95_high':(mu+ci).tolist()}
    r={'metrics':['safe_stage','safe_episode','risk_any','mean_error_m','pause_drift_m'],'results':raw}
    (out/'results.json').write_text(json.dumps(r,indent=2)+'\n')
    return r
def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['development','development2','test'],required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    out=ROOT/a.split;out.mkdir(exist_ok=True);prior=fit_prior();np.save(out/'prior.npy',prior)
    seeds=P[a.split+'_seeds'];jobs=[(str(out),s,c,arm,prior) for c in P['conditions'] for s in seeds for arm in P['arms']]
    t0=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,v in enumerate(ex.map(execute,jobs),1):
            if i%4==0:print(i,len(jobs),round(time.time()-t0,1),flush=True)
    print(json.dumps(summary(out,seeds),indent=2),flush=True)
if __name__=='__main__':main()
