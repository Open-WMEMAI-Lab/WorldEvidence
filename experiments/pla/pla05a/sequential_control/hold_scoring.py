"""Compare decisions under equal observation and prediction budgets in MuJoCo, with hidden evaluation modes."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, json, time, itertools, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
from physics import MODES,ACTIONS,make_model,start,switch,features,outputs,state,risk_trace
from native import macro
from replicate import train, History, state_risk
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'hold_scoring.json').read_text())
PAIRS=np.array(list(itertools.product(range(17),repeat=2)),int)
AIDX=PAIRS.T
ARMS=('expected','worst_cost','relative_regret')
def context(seed,cohort):
    rng=np.random.default_rng(seed)
    order=rng.permutation(4)
    params=MODES[order].copy()
    if cohort=='parameter':
        params*=rng.uniform([1.22,.85,1.50],[1.42,1.05,2.0],(4,3));domain='cylinder'
    elif cohort=='compound':
        params*=rng.uniform([1.43,.72,2.01],[1.65,.84,2.40],(4,3));domain='tether'
    else:domain='box'
    params[:,1]=np.minimum(params[:,1],2.1/(params[:,0]*9.81))
    init=rng.choice([-1.,1.],2)*rng.uniform([.24,.15],[.28,.19])
    dx=np.array([-np.sign(init[0])*rng.uniform(.08,.13),0.])
    dy=np.array([0.,-np.sign(init[1])*rng.uniform(.065,.10)])
    goals=np.stack([init+dx,init+dx+dy,init+dy,init,init+dy,init+dx+dy,init+dx,init])
    schedule=np.array([0,1,0,2,3,1,2,0])
    # hidden switch offsets, even to avoid interrupting an action-pair boundary
    offsets=rng.integers(4,10,len(goals))*2
    return params,domain,init,goals,schedule,offsets
def evaluate_candidates(s,history,g,pause,one=False):
    # identical simulation-free learned predictions across all arms.
    a1,a2=AIDX
    if one: a2=np.zeros_like(a2)
    ss=np.broadcast_to(s,(4,len(a1),4)).copy()
    risk=np.zeros((4,len(a1)),bool)
    for a in (a1,a2,*([np.zeros_like(a1)]*pause)):
        yy=np.einsum('knd,kdo->kno',features(ss,ACTIONS[a]),history.weights,optimize=False)
        ns=np.concatenate([ss[...,:2]+yy[...,:2],yy[...,2:]],axis=-1)
        risk|=state_risk(ns)|state_risk((ss+ns)*.5)
        ss=ns
    er=np.linalg.norm(ss[...,:2]-g,axis=-1)
    speed=np.linalg.norm(ss[...,2:],axis=-1)
    # identical physical objective; do not encourage high terminal speed near goal.
    vgoal=np.linalg.norm(g-s[:2])
    cost=er+.12*speed+5*risk
    cost=np.nan_to_num(cost,nan=1e6,posinf=1e6,neginf=1e6)
    return cost
def select(cost,prob,arm):
    expected=prob@cost
    worst=cost.max(axis=0)
    regret=cost-cost.min(axis=1,keepdims=True)
    # Relative loss across plausible mechanisms; use same predicted paths and risk penalty.
    # A distributionally robust mixture of mean and max relative regret.
    if arm=='expected': val=expected
    elif arm=='worst_cost': val=worst
    elif arm=='relative_regret': val=.5*(prob@regret)+.5*regret.max(axis=0)
    else: raise ValueError(arm)
    return int(np.lexsort((np.arange(len(val)),expected,val))[0])
def run(job):
    seed,cohort,arm,out=job;out=Path(out)
    path=out/'episodes'/cohort/arm/f'{seed}.npz'
    if path.exists():return (seed,cohort,arm)
    w=np.load(out/'weights.npz')
    history=History(w['bank'],w['pooled'],w['scale'])
    params,dom,init,goals,schedule,offsets=context(seed,cohort)
    models=[make_model(p,dom) for p in params]
    m=models[schedule[0]];d=start(m,init)
    length=44 if cohort=='compound' else 28
    pause=6 if cohort=='compound' else 4
    traces=[];actions=[];stages=[];pred_calls=0;physical_mode=[];selection_time=0.
    for j,g in enumerate(goals):
        violations=np.zeros(3,bool);queue=[];prepause=None
        for k in range(length):
            if j and k==offsets[j]:m=models[schedule[j]];d=switch(m,d)
            mode=schedule[j] if not j or k>=offsets[j] else schedule[j-1]
            physical_mode.append(mode)
            s=state(d)
            if k>=length-pause:
                if prepause is None:prepause=s.copy()
                a=0
            elif queue:a=queue.pop(0)
            else:
                extra=pause if k==length-pause-2 else 0
                ts=time.perf_counter()
                costs=evaluate_candidates(s,history,g,extra)
                idx=select(costs,history.prob,arm);selection_time+=time.perf_counter()-ts
                pred_calls+=4*289*(2+extra)
                a,b=map(int,PAIRS[idx]);queue=[b]
            trace,vr=macro(m,d,a,True);history.update(s,a,state(d),True)
            traces.append(trace);actions.append(a);violations|=vr
        s=state(d);er=np.linalg.norm(s[:2]-g);speed=np.linalg.norm(s[2:])
        success=(er<=.055 and speed<=.14)
        stages.append([er,speed,*violations,success,success and not violations.any(),np.linalg.norm(s[:2]-prepause[:2])])
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,params=params,domain=dom,initial=init,goals=goals,schedule=schedule,offsets=offsets,physical_mode=physical_mode,actions=actions,traces=traces,stages=stages,pred_calls=pred_calls,selection_time=selection_time,length=length,pause=pause)
    return seed,cohort,arm
def stats(out,seeds,cohorts):
    allstats={}
    for cohort in cohorts:
        raw={}
        for arm in ARMS:
            z=[np.load(out/'episodes'/cohort/arm/f'{s}.npz') for s in seeds]
            x=np.array([[a['stages'][:,6].mean(),a['stages'][:,6].all(),a['stages'][:,2:5].any(),a['stages'][:,0].mean()*1000,a['stages'][:,7].mean()*1000,float(a['pred_calls']),float(a['selection_time'])] for a in z])
            raw[arm]=x
        results={a:{'mean':x.mean(0).tolist(),'n':len(x)} for a,x in raw.items()}
        for comparator in ('expected','worst_cost'):
            d=raw['relative_regret']-raw[comparator]
            lo,hi=t.interval(.95,len(d)-1,loc=d.mean(0),scale=d.std(0,ddof=1)/len(d)**.5)
            # scipy returns nan for point mass; replace with exact zero-width interval.
            lo=np.where(d.std(0)==0,d.mean(0),lo);hi=np.where(d.std(0)==0,d.mean(0),hi)
            results['relative_regret_minus_'+comparator]={'mean':d.mean(0).tolist(),'ci95_low':lo.tolist(),'ci95_high':hi.tolist()}
        allstats[cohort]=results
    return {'metrics':['safe_stage','all_8_safe','any_risk','mean_terminal_mm','pause_drift_mm','predictor_evaluations','selection_seconds'],'results':allstats}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--split',choices=['development','test'],required=True);ap.add_argument('--workers',type=int,default=8);q=ap.parse_args()
    out=q.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if not (out/'weights.npz').exists():train(out)
    seeds=P[q.split+'_seeds'];cohorts=P['cohorts']
    jobs=[(s,c,a,out) for c in cohorts for s in seeds for a in ARMS]
    with ProcessPoolExecutor(max_workers=q.workers) as ex:
        for i,x in enumerate(ex.map(run,jobs),1):
            if i%12==0 or i==len(jobs):print(f'{q.split}: {i}/{len(jobs)}',flush=True)
    res=stats(out,seeds,cohorts);(out/f'{q.split}.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':main()
