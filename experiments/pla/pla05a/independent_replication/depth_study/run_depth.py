"""Independent planning-depth and neural cue controls; native MuJoCo execution."""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import argparse, ctypes as ct, hashlib, json, sys, time, subprocess, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from physics import ACTIONS, MODES, features, make_model, state, start, switch, step, risk_trace
from native import macro
from replicate import context, History, SEQ, P, terminal_score, state_risk, track_score
COHORTS=P['evaluation']['cohorts']
ARMS=['markov_h1','markov_h10','markov_h10_riskfree','neural_cue_tracker','neural_cue_h10']
PROTOCOL=json.loads((HERE/'PROTOCOL.json').read_text())
if not (HERE/'beam.so').exists():subprocess.run(['cc','-O3','-shared','-fPIC',str(HERE/'beam.c'),'-o',str(HERE/'beam.so'),'-lm'],check=True)
fbeam=ct.CDLL(str(HERE/'beam.so')).bank_beam
fbeam.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_void_p]
fbeam.restype=ct.c_int
def bank_beam(s,w,gs,pause,H,mode):
    args=[np.ascontiguousarray(x,dtype=np.float64) for x in (s,ACTIONS,w,gs)]
    mask=np.ascontiguousarray(pause,np.int32);info=np.zeros(3,np.int32)
    a=fbeam(*(x.ctypes.data for x in args),mask.ctypes.data,H,mode,info.ctypes.data)
    return a,info
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fit_neural(out):
    source=HERE.parent/'run/train.npz';development=HERE.parent/'run/development.npz'
    with np.load(source) as z:
        x=np.c_[z['x'],np.eye(4)[z['mode']]];y=z['y']
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-8]=1.
    ym=y.mean(0);ys=y.std(0);ys[ys<1e-8]=1.
    x=(x-mu)/sd;y=(y-ym)/ys
    arrays={'mu':mu,'sd':sd,'ym':ym,'ys':ys};metrics=[]
    for seed in (81,82,83):
        m=MLPRegressor(hidden_layer_sizes=(48,48),activation='relu',solver='adam',batch_size=256,max_iter=120,random_state=seed,learning_rate_init=.001,tol=0,n_iter_no_change=121,early_stopping=False)
        st=time.time()
        with warnings.catch_warnings(record=True) as warns:
            warnings.simplefilter('always',ConvergenceWarning)
            m.fit(x,y)
        for i,(w,b) in enumerate(zip(m.coefs_,m.intercepts_)):
            arrays[f'w{seed}_{i}']=w;arrays[f'b{seed}_{i}']=b
        arrays[f'loss{seed}']=np.array(m.loss_curve_)
        metrics.append({'seed':seed,'epochs':int(m.n_iter_),'final_train_loss':float(m.loss_), 'warnings':[str(w.message) for w in warns], 'seconds':time.time()-st})
        print(f'Neural seed {seed}: {m.n_iter_} epochs, {time.time()-st:.1f}s',flush=True)
    with np.load(development) as z:
        p=neural_raw(np.c_[z['x'],np.eye(4)[z['mode']]],arrays)
        metrics_dev={'rmse_outputs':np.sqrt(np.mean((p-z['y'])**2,axis=0)).tolist()}
    np.savez(out/'neural_weights.npz',**arrays)
    (out/'training_receipt.json').write_text(json.dumps({'train_sha256':digest(source),'development_sha256':digest(development),'bank_sha256':digest(HERE.parent/'run/weights.npz'),'protocol_sha256':digest(HERE/'PROTOCOL.json'),'train_rows':9600,'development_rows':2400,'training':metrics,'development_metrics':metrics_dev},indent=2)+'\n')
def neural_raw(x,arr):
    x=(x-arr['mu'])/arr['sd'];y=np.zeros((len(x),4))
    for seed in (81,82,83):
        z=np.maximum(x@arr[f'w{seed}_0']+arr[f'b{seed}_0'],0)
        z=np.maximum(z@arr[f'w{seed}_1']+arr[f'b{seed}_1'],0)
        y+=z@arr[f'w{seed}_2']+arr[f'b{seed}_2']
    return y*(arr['ys']/3)+arr['ym']
def neural_transition(s,a,cue,arr):
    s=np.asarray(s)
    X=features(s,ACTIONS[a])
    z=neural_raw(np.c_[X,np.broadcast_to(np.eye(4)[cue],(len(X),4))],arr)
    z[:,:2]+=s[:,:2]
    return z
def neural_beam(s,cue,arr,gs,pause,H):
    states=s[None,:];costs=np.zeros(1);first=None;count=0
    for h in range(H):
        na=1 if pause[h] else 17
        aa=np.tile(np.arange(na),len(states));ss=np.repeat(states,na,axis=0)
        ns=neural_transition(ss,aa,cue,arr);count+=len(ns)
        risk=state_risk(ns)|state_risk(.5*(ss+ns))
        cs=np.repeat(costs,na)+np.linalg.norm(ns[:,:2]-gs[h],axis=1)+.12*np.linalg.norm(ns[:,2:],axis=1)+5*risk
        cs=np.nan_to_num(cs,nan=1e12,posinf=1e12,neginf=1e12)
        fa=aa if h==0 else np.repeat(first,na)
        ids=np.argsort(cs,kind='stable')[:6];states=ns[ids];costs=cs[ids];first=fa[ids]
    return int(first[0]),np.array([count,0,0])
def episode(job):
    out,seed,cohort,arm=job;out=Path(out);path=out/'episodes'/cohort/arm/f'{seed}.npz'
    if path.exists():return seed,cohort,arm
    order,params,domain,initial,goals=context(seed,cohort)
    with np.load(HERE.parent/'run/weights.npz') as w:h=History(w['bank'],w['pooled'],w['scale'])
    nn=None
    if arm.startswith('neural'):
        with np.load(out/'neural_weights.npz') as a:nn={k:a[k] for k in a.files}
    models=[make_model(p,domain) for p in params]
    m=models[SEQ[0]];d=start(m,initial)
    length=44 if cohort in ('tether_ood','compound_ood') else 28
    pause=6 if cohort=='compound_ood' else 4
    trace=[];actions=[];stages=[];belief=[];planner=[]
    g_all=np.repeat(goals,length,axis=0);mask=np.tile(np.arange(length)>=length-pause,8)
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        violations=np.zeros(3,bool);prepause=None
        for k in range(length):
            s=state(d);cue=int(order[SEQ[j]])
            if cohort=='cue_shift':cue=(cue+1)%4
            ix=j*length+k
            if mask[ix]:
                a=0;info=np.zeros(3,int)
                if k==length-pause:prepause=s.copy()
            elif arm=='neural_cue_tracker':
                nxt=neural_transition(np.broadcast_to(s,(17,4)),np.arange(17),cue,nn)
                a=int(np.argmin(np.nan_to_num(track_score(s,nxt,g),nan=1e12,posinf=1e12)));info=np.array([17,0,0])
            else:
                H=min(1 if arm=='markov_h1' else 10,len(g_all)-ix)
                gs=g_all[ix:ix+H];ps=mask[ix:ix+H]
                if arm=='neural_cue_h10':a,info=neural_beam(s,cue,nn,gs,ps,H)
                else:a,info=bank_beam(s,h.model('markov_tracker',cue),gs,ps,H,int(arm.endswith('riskfree')))
            tr,risk=macro(m,d,int(a),True);nxt=state(d)
            violations|=risk;trace.append(tr);actions.append(a);belief.append(h.prob.copy());planner.append(info)
            if not arm.startswith('neural'):h.update(s,a,nxt,False)
        s=state(d);score,success=terminal_score(s,g);safe=success and not violations.any()
        stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violations,success,safe,np.linalg.norm(s[:2]-prepause[:2])])
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,initial=initial,params=params,order=order,goals=goals,stages=stages,actions=actions,traces=trace,belief=belief,planner=planner,domain=domain,length=length,pause=pause);tmp.replace(path)
    return seed,cohort,arm
def paired(a,b):
    delta=a-b;mu=delta.mean(0);ci=t.ppf(.975,len(delta)-1)*delta.std(0,ddof=1)/np.sqrt(len(delta))
    return {'contexts':len(delta),'mean':mu.tolist(),'ci95_low':(mu-ci).tolist(),'ci95_high':(mu+ci).tolist()}
def summarize(out):
    values={};results={};metrics=['safe_stage','safe_episode','risk_any','mean_error_m','pause_drift_m','planner_evals']
    for c in COHORTS:
        results[c]={}
        for arm in ARMS:
            files=sorted((out/'episodes'/c/arm).glob('*.npz'))
            rows=[]
            for p in files:
                with np.load(p) as z:
                    s=z['stages'];rows.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any(),s[:,1].mean(),s[:,8].mean(),z['planner'][:,0].sum()])
            if not rows:continue
            v=np.array(rows);values[(c,arm)]=v
            results[c][arm]=dict(zip(metrics,v.mean(0).tolist()),episodes=len(v))
        for a,b in [('markov_h10','markov_h1'),('markov_h10','markov_h10_riskfree'),('neural_cue_h10','neural_cue_tracker')]:
            if (c,a) in values and (c,b) in values and len(values[c,a])==len(values[c,b])==12:results[c][f'{a}_minus_{b}']=paired(values[c,a],values[c,b])
    cue={}
    for a in ARMS:
        if ('ID',a) in values and ('cue_shift',a) in values and len(values['ID',a])==len(values['cue_shift',a])==12:cue[a]=paired(values['cue_shift',a],values['ID',a])
    result={'metric_order':metrics,'cohorts':results,'paired_cue_shift_minus_ID':cue}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--out',type=Path,default=HERE/'run');pa.add_argument('--workers',type=int,default=3);pa.add_argument('--summary-only',action='store_true');a=pa.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if a.summary_only:print(json.dumps(summarize(out),indent=2));return
    start_time=time.time()
    if not (out/'neural_weights.npz').exists():fit_neural(out)
    # Populate comparative arms in rounds, preserving complete matched contexts.
    jobs=[(str(out),seed,c,arm) for c in COHORTS for seed in P['evaluation']['harder_seeds' if c=='compound_ood' else 'seeds'] for arm in ARMS]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,row in enumerate(ex.map(episode,jobs,chunksize=1),1):
            if i%10==0:print(f'{i}/{len(jobs)} episodes ({time.time()-start_time:.1f}s)',flush=True)
    print(json.dumps(summarize(out),indent=2));print(f'Total seconds: {time.time()-start_time:.1f}',flush=True)
if __name__=='__main__':main()
