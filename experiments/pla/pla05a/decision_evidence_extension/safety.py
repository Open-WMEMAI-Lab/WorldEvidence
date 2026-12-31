"""Evaluate local evidence residuals and phase-specific constraints in MuJoCo.
The planner observes physical transitions rather than simulator parameters."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,itertools,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import numpy as np
from scipy.stats import t
from physics import MODES,ACTIONS,make_model,start,switch,features,outputs,state,risk_trace
from native import macro
from replicate import History,state_risk
from pause_aware import context,PAIRS,AIDX
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'safety_protocol.json').read_text())
def local_weights(history,buf,lam,window):
    """Fit posterior-independent residual to each currently retained mode, on recent observed transitions."""
    if len(buf)<4:return history.weights.copy()
    xx,yy=zip(*list(buf)[-window:]);X=np.stack(xx);Y=np.stack(yy)
    decay=.9**np.arange(len(X)-1,-1,-1)
    G=X.T@(X*decay[:,None])+lam*np.eye(X.shape[1])
    residual=Y[None,:,:]-np.einsum('nd,kdo->kno',X,history.weights)
    rhs=np.einsum('nd,kno,n->kdo',X,residual,decay)
    return history.weights+np.linalg.solve(np.broadcast_to(G,(4,*G.shape)),rhs)
def score_paths(s,W,g,pause,margin=0.,speed_buffer=0.):
    ss=np.broadcast_to(s,(4,len(PAIRS),4)).copy()
    risk=np.zeros((4,len(PAIRS)),bool)
    # Geometry-based available constraints. Margin is a fixed declared buffer;
    # no true hidden physics or future microstate is supplied.
    def risky(x):
        if margin==0 and speed_buffer==0:return state_risk(x)
        p=x[...,:2];v=x[...,2:]
        return ((abs(p[...,0])<.042+margin)&(abs(p[...,1])<.065+margin))|(abs(p[...,0])>.5-margin)|(abs(p[...,1])>.29-margin)|(np.linalg.norm(v,axis=-1)>.75-speed_buffer-margin/.12)|(~np.all(np.isfinite(x),axis=-1))
    for k,a in enumerate((AIDX[0],AIDX[1],*([np.zeros(len(PAIRS),int)]*pause))):
        yy=np.einsum('knd,kdo->kno',features(ss,ACTIONS[a]),W,optimize=False)
        ns=np.concatenate([ss[...,:2]+yy[...,:2],yy[...,2:]],axis=-1)
        risk|=risky(ns)|risky((ss+ns)*.5)
        ss=ns
        loss=np.nan_to_num(np.linalg.norm(ss[...,:2]-g,axis=-1)+.12*np.linalg.norm(ss[...,2:],axis=-1),nan=1e6,posinf=1e6,neginf=1e6)
        if k==1:early_loss=loss.copy();early_risk=risk.copy()
    return early_loss,loss,early_risk,risk
def select(s,W,p,g,pause,arm,final,errors):
    calibrated=arm.get('local',False);phase=arm.get('phase',False);margin=arm.get('margin',0.)
    buffer=arm.get('speed_buffer',0.)
    if arm.get('adaptive',False) and len(errors)>=4:buffer+=min(.18,float(np.quantile(errors,.9)))
    e,h,er,hr=score_paths(s,W,g,pause,margin,buffer)
    # evaluate the same 289 paths through the hypothetical hold.
    if final:value=p@(h+5*hr)
    elif arm['score']=='endpoint':value=p@(e+5*er)
    elif phase:
        # Before a scheduled hold, screen only the prefix that will actually be executed.
        value=p@(.5*e+.5*h+5*er)
    else:value=p@(.5*(e+5*er)+.5*(h+5*hr))
    immediate=p@(e+5*er)
    if arm.get('robust',False):
        # Prioritize smallest fraction of possible-mode violations; equal objective within risk tier.
        flag=hr if final else er
        return int(np.lexsort((np.arange(len(value)),immediate,value,flag.mean(axis=0)))[0])
    return int(np.lexsort((np.arange(len(value)),immediate,value))[0])
def run(job):
    seed,cohort,arm_name,arm,out=job;out=Path(out)
    path=out/'episodes'/cohort/arm_name/f'{seed}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return str(path)
    w=np.load(ROOT/'weights.npz');history=History(w['bank'],w['pooled'],w['scale'])
    params,dom,init,goals,schedule,offsets=context(seed,cohort)
    models=[make_model(p,dom) for p in params];m=models[schedule[0]];d=start(m,init)
    length=44 if cohort=='compound' else 28;pause=6 if cohort=='compound' else 4
    buf=deque(maxlen=40);errors=deque(maxlen=16);traces=[];actions=[];stages=[];pred_calls=0;selection_time=0.;physical_mode=[]
    for j,g in enumerate(goals):
        violations=np.zeros(3,bool);queue=[];prepause=None
        for k in range(length):
            if j and k==offsets[j]:m=models[schedule[j]];d=switch(m,d)
            mode=schedule[j] if not j or k>=offsets[j] else schedule[j-1];physical_mode.append(mode)
            s=state(d)
            if k>=length-pause:
                if prepause is None:prepause=s.copy()
                a=0
            elif queue:a=queue.pop(0)
            else:
                ts=time.perf_counter();final=k==length-pause-2
                W=local_weights(history,buf,arm['lambda'],arm['window']) if arm.get('local',False) else history.weights
                idx=select(s,W,history.prob,g,pause,arm,final,errors)
                selection_time+=time.perf_counter()-ts;pred_calls+=4*289*(2+pause)
                a,b=map(int,PAIRS[idx]);queue=[b]
            expected_v=features(s,ACTIONS[a])@history.model('online_tracker',0)
            tr,vr=macro(m,d,a,True);nxt=state(d)
            errors.append(max(0.,float(np.linalg.norm(nxt[2:])-np.linalg.norm(expected_v[2:]))))
            buf.append((features(s,ACTIONS[a]),outputs(s,nxt)))
            history.update(s,a,nxt,True)
            traces.append(tr);actions.append(a);violations|=vr
        s=state(d);er=np.linalg.norm(s[:2]-g);speed=np.linalg.norm(s[2:]);success=(er<=.055 and speed<=.14)
        stages.append([er,speed,*violations,success,success and not violations.any(),np.linalg.norm(s[:2]-prepause[:2])])
    np.savez_compressed(path,params=params,domain=dom,initial=init,goals=goals,schedule=schedule,offsets=offsets,physical_mode=physical_mode,actions=actions,traces=traces,stages=stages,pred_calls=pred_calls,selection_time=selection_time,length=length,pause=pause,arm_name=arm_name)
    return str(path)
def summarize(out,seeds,cohorts,arms):
    allstat={}
    for cohort in cohorts:
        raw={}
        for a in arms:
            rows=[]
            for s in seeds:
                with np.load(out/'episodes'/cohort/a/f'{s}.npz') as z:
                    st=z['stages'];rows.append([st[:,6].mean(),st[:,6].all(),st[:,2:5].any(),st[:,0].mean()*1000,st[:,7].mean()*1000,float(z['pred_calls']),float(z['selection_time'])])
            raw[a]=np.array(rows)
        r={a:{'n':len(x),'mean':x.mean(0).tolist()} for a,x in raw.items()}
        for a in arms:
            for b in ['endpoint','phase']:
                if a==b:continue
                d=raw[a]-raw[b];mu=d.mean(0);half=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d))
                r[a+'_minus_'+b]={'mean':mu.tolist(),'low':(mu-half).tolist(),'high':(mu+half).tolist()}
        allstat[cohort]=r
    return {'metrics':['safe_stage','all_8_safe','risk_any','mean_terminal_mm','pause_drift_mm','prediction_calls','selection_seconds'],'results':allstat}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=6);q=ap.parse_args()
    out=q.out.resolve();out.mkdir(parents=True,exist_ok=True)
    seeds=P[q.split+'_seeds'];cohorts=P[q.split+'_cohorts']
    arms=P['development_arms'] if q.split=='dev' else json.loads((ROOT/'safety_confirmatory_arms.json').read_text())
    assert all(a in P['development_arms'] and P['development_arms'][a]==v for a,v in arms.items())
    jobs=[(s,c,a,v,out) for c in cohorts for s in seeds for a,v in arms.items()]
    with ProcessPoolExecutor(max_workers=q.workers) as ex:
        for i,_ in enumerate(ex.map(run,jobs),1):
            if i%8==0 or i==len(jobs):print(f'{q.split}: {i}/{len(jobs)}',flush=True)
    m=summarize(out,seeds,cohorts,arms);(out/f'{q.split}.json').write_text(json.dumps(m,indent=2,allow_nan=False)+'\n')
    print(json.dumps(m,indent=2),flush=True)
if __name__=='__main__':main()
