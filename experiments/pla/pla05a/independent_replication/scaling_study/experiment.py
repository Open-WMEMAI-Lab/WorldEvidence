from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import argparse, ctypes as ct, hashlib, json, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
sys.path.insert(0,str(PARENT))
from replicate import P,SEQ,fit_ridge,History,context,transition,track_score,terminal_score,learned_anticipate,state_risk
from physics import ACTIONS,make_model,start,switch,state
from native import macro
PROT=json.loads((ROOT/'protocol.json').read_text())
SIZES=(1200,2400,4800,9600)
SCALE_ARMS=('online_tracker','online_anticipation')
GUARD_ARMS=('soft_guard','hard_guard')
SCALE_COHORTS=('ID','tether_ood','compound_ood')
GUARD_COHORTS=('ID','parameter_ood','tether_ood','compound_ood')
def hashfile(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fit(out):
    trainpath=PARENT/'run/train.npz';devpath=PARENT/'run/development.npz'
    data=np.load(trainpath);dev=np.load(devpath)
    x,y,m=(data[k] for k in ['x','y','mode'])
    xd,yd,md=(dev[k] for k in ['x','y','mode'])
    selected={}
    for size in SIZES:
        n=size//4
        idx=np.concatenate([np.flatnonzero(m==k)[:n] for k in range(4)])
        chosen=x[idx];target=y[idx];modes=m[idx]
        w=np.stack([fit_ridge(chosen[modes==k],target[modes==k]) for k in range(4)])
        pool=fit_ridge(chosen,target)
        scales=[]
        for k in range(4):
            r=xd[md==k]@w[k]-yd[md==k]
            scales.append(np.maximum(np.sqrt(np.mean(r*r,axis=0)),[.005,.005,.05,.05]))
        p=out/f'weights_{size}.npz';np.savez(p,bank=w,pooled=pool,scale=np.array(scales),indices=idx)
        selected[str(size)]={'samples':len(idx),'complete_source_trajectories_per_mode':n//20,'weights_sha256':hashfile(p)}
    lock=dict(training_sha256=hashfile(trainpath),development_sha256=hashfile(devpath),weights=selected)
    (out/'training_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    return lock

def build_beam():
    target=ROOT/'beam.so'
    if not target.exists():
        subprocess.run(['cc','-O3','-shared','-fPIC',str(ROOT/'beam.c'),'-o',str(target),'-lm'],check=True)
    lib=ct.CDLL(str(target));fn=lib.bank_beam
    fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p];fn.restype=ct.c_int
    return fn
BEAM=build_beam()
def guard_action(s,w,goals,stage,step,length,pause,hard):
    """Identical shared C beam as depth study, with additional instrumentation."""
    H=min(10,8*length-stage*length-step)
    schedule=np.arange(stage*length+step,stage*length+step+H)
    future_goals=np.ascontiguousarray(goals[schedule//length],dtype=np.float64)
    future_pause=np.ascontiguousarray(schedule%length>=length-pause,dtype=np.int32)
    state0=np.ascontiguousarray(s,dtype=np.float64)
    weights=np.ascontiguousarray(w,dtype=np.float64)
    menu=np.ascontiguousarray(ACTIONS,dtype=np.float64)
    info=np.zeros(5,np.int32)
    action=BEAM(state0.ctypes.data,menu.ctypes.data,weights.ctypes.data,future_goals.ctypes.data,future_pause.ctypes.data,H,2 if hard else 0,info.ctypes.data)
    return action,np.array([info[0],info[3],info[1],info[2],info[4]])

def execute(job):
    output,kind,cohort,seed,size,arm=job
    out=Path(output);path=out/'episodes'/kind/cohort/str(size)/arm/f'{seed}.npz'
    if path.exists():return str(path),0
    with np.load(out/f'weights_{size}.npz') as d:
        h=History(d['bank'],d['pooled'],d['scale'])
    order,params,domain,init,goals=context(seed,cohort)
    models=[make_model(p,domain) for p in params]
    m=models[SEQ[0]];d=start(m,init)
    length=44 if cohort in ('tether_ood','compound_ood') else 28
    pause=6 if cohort=='compound_ood' else 4
    traces=[];actions=[];stages=[];belief=[];diagnostics=[];queue=[]
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        violation=np.zeros(3,bool);prepause=None
        for k in range(length):
            s=state(d);cue=int(order[SEQ[j]])
            diag=np.zeros(5,int)
            if k>=length-pause:
                a=0
                if k==length-pause:prepause=s.copy()
            elif kind=='guard':
                a,diag=guard_action(s,h.model(arm,cue),goals,j,k,length,pause,arm=='hard_guard')
            elif arm=='online_anticipation' and k==length-pause-2:
                pair=learned_anticipate(s,h.model(arm,cue),g,pause)
                a=pair[0];queue=[pair[1]]
            elif queue:a=queue.pop(0)
            else:
                w=h.model(arm,cue);pred=transition(np.broadcast_to(s,(17,4)),np.arange(17),w)
                scores=np.nan_to_num(track_score(s,pred,g),nan=1e9,posinf=1e9)
                a=int(np.argmin(scores))
            q,r=macro(m,d,int(a),True);nxt=state(d)
            violation|=r;traces.append(q);actions.append(a);belief.append(h.prob.copy());diagnostics.append(diag)
            h.update(s,a,nxt,kind=='scaling')
        s=state(d);_,success=terminal_score(s,g)
        safe=bool(success and not violation.any())
        stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violation,success,safe,np.linalg.norm(s[:2]-prepause[:2])])
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,initial=init,params=params,order=order,goals=goals,stages=stages,actions=actions,traces=traces,belief=belief,guard_diagnostics=np.array(diagnostics),domain=domain,length=length,pause=pause)
    tmp.replace(path);return str(path),len(actions)
def seeds(c):
    return P['evaluation']['harder_seeds' if c=='compound_ood' else 'seeds']
def list_jobs(out,kinds):
    jobs=[]
    if 'scaling' in kinds:
        jobs.extend((str(out),'scaling',c,s,z,a) for c in SCALE_COHORTS for s in seeds(c) for z in SIZES for a in SCALE_ARMS)
    if 'guard' in kinds:
        jobs.extend((str(out),'guard',c,s,9600,a) for c in GUARD_COHORTS for s in seeds(c) for a in GUARD_ARMS)
    return jobs
def metric_rows(paths):
    rows=[]
    for path in paths:
        with np.load(path) as z:
            s=z['stages'];diag=z['guard_diagnostics']
            rows.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any(),s[:,1].mean(),s[:,8].mean(),diag[:,0].sum(),diag[:,1].sum(),diag[:,2].sum(),diag[:,3].sum()])
    return np.asarray(rows,dtype=float)
METRICS=['safe_stage','safe_episode','risk_any','mean_error_m','pause_drift_m','guard_expansions','predicted_unsafe_candidates','fallbacks','first_step_fallbacks']
def paired(arr,ref):
    d=arr-ref;n=len(d);mean=d.mean(0);delta=t.ppf(.975,n-1)*d.std(0,ddof=1)/np.sqrt(n)
    return {name:dict(mean=float(mean[i]),low=float(mean[i]-delta[i]),high=float(mean[i]+delta[i])) for i,name in enumerate(METRICS)}
def results(out):
    report={'qualification':{},'scaling':{},'guard':{}}
    for c in set(SCALE_COHORTS+GUARD_COHORTS):
        paths=[PARENT/'run/episodes'/c/'exact_anticipation'/f'{s}.npz' for s in seeds(c)]
        if all(p.exists() for p in paths):
            x=np.array([np.load(p)['stages'][:,7] for p in paths]);avg=float(x.mean())
            report['qualification'][c]={'reference':'parent exact_anticipation','episodes':len(paths),'safe_stage':avg,'qualifies':avg>=.9}
        else:report['qualification'][c]={'pending_reference':True,'n_available':sum(p.exists() for p in paths)}
    for kind,cohorts,sizes,arms in [('scaling',SCALE_COHORTS,SIZES,SCALE_ARMS),('guard',GUARD_COHORTS,(9600,),GUARD_ARMS)]:
        for c in cohorts:
            report[kind][c]={};arrs={}
            for size in sizes:
                rr={}
                for arm in arms:
                    paths=[out/'episodes'/kind/c/str(size)/arm/f'{s}.npz' for s in seeds(c)]
                    if not all(p.exists() for p in paths):
                        rr[arm]={'incomplete':sum(p.exists() for p in paths)};continue
                    arr=metric_rows(paths);arrs[size,arm]=arr
                    rr[arm]={'episodes':len(arr),**dict(zip(METRICS,map(float,arr.mean(0))))}
                if all((size,a) in arrs for a in arms):rr['paired_'+arms[1]+'_minus_'+arms[0]]=paired(arrs[size,arms[1]],arrs[size,arms[0]])
                report[kind][c][str(size)]=rr
            if kind=='scaling':
                for arm in arms:
                    if (9600,arm) in arrs and (1200,arm) in arrs:
                        report[kind][c]['full_minus_smallest_'+arm]=paired(arrs[9600,arm],arrs[1200,arm])
    (out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'run');p.add_argument('--workers',type=int,default=2);p.add_argument('--kind',choices=['all','scaling','guard','results'],default='all');p.add_argument('--execute-shared',action='store_true',help='Independently re-execute parent full-size and depth soft arms rather than reuse matched native recordings');args=p.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.kind=='results':print(json.dumps(results(out),indent=2));return
    if not (out/'training_lock.json').exists():
        print(json.dumps(fit(out),indent=2),flush=True)
    kinds=('scaling','guard') if args.kind=='all' else (args.kind,)
    jobs=list_jobs(out,kinds)
    if not args.execute_shared:
        jobs=[j for j in jobs if not (j[1]=='scaling' and j[4]==9600) and not (j[1]=='guard' and j[5]=='soft_guard')]
    started=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        future=[ex.submit(execute,j) for j in jobs]
        for n,f in enumerate(as_completed(future),1):
            path,steps=f.result()
            if n%12==0 or n==len(jobs):
                print(f'{n}/{len(jobs)} saved {path} ({steps} new macros) after {time.time()-started:.1f}s',flush=True)
    print(json.dumps(results(out),indent=2),flush=True)
if __name__=='__main__':main()
