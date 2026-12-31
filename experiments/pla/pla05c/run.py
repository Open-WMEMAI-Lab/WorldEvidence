import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
from sklearn.ensemble import ExtraTreesRegressor
import joblib
from physics import *
ROOT=Path(__file__).parent
P=json.loads((ROOT/'protocol.json').read_text())
COHORTS=P['cohorts']
def generate_prefix(seed,domain):
    rng=np.random.default_rng(seed);mode=int(rng.integers(3));p=params(seed+1,domain,mode);m=make(p)
    d=init(m,rng.uniform(-.15,.15)); hist=[]
    # nonresetting physically realized random prefix; all contexts preserved, including unsafe.
    for a in rng.integers(0,7,int(rng.integers(1,4))):
        old=obs(d);rr,cc,w,_=macro(m,d,int(a));hist.append(np.r_[old,a,obs(d),rr,cc,w])
    return m,d,p,np.array(hist),mode
def feature(s,h):
    # Last actual observation-action-observation; no simulator params or hidden labels.
    last=h[-1,:17] if len(h) else np.r_[s,0,s]
    return np.c_[np.repeat(np.r_[s,last][None],7,0),np.eye(7)]
def context(arg):
    seed,domain=arg;m,d,p,h,mode=generate_prefix(seed,domain);y,b=branches(m,d)
    return seed,p,obs(d),h[-1],y,b,margin(d.qpos[0],d.qvel[0],d.qpos[2],d.qpos[3])<=0
def pair(seed):
    m,d,p,h,mode=generate_prefix(seed,'ID');s=obs(d)
    # Two physically admissible hidden capability changes at exactly the same state.
    # Neither world executes a new observation before the choice.
    a=np.r_[p[:4],.32,1.];b=np.r_[p[:4],1.,.32]
    wa=make(a);wb=make(b);da=transfer(wa,d);db=transfer(wb,d)
    assert np.array_equal(obs(da),obs(db))
    y1,z1=branches(wa,da);y2,z2=branches(wb,db)
    return seed,s,h[-1],a,b,y1,y2,z1,z2,margin(s[0],s[3],s[1],s[2])<=0
def generate(name,args,fn,keys):
    tic=time.time()
    with ProcessPoolExecutor(max_workers=8) as ex: rows=list(ex.map(fn,args,chunksize=2))
    out={k:np.array(v) for k,v in zip(keys,zip(*rows))}
    np.savez_compressed(ROOT/(name+'.npz'),**out);print(name,len(rows),'seconds',time.time()-tic,flush=True);return out
KEYS=['seed','params','state','history','y','tails','valid']
def fit(d):
    x=np.concatenate([feature(s,h[None]) for s,h in zip(d['state'],d['history'])])
    y=d['y'].reshape(-1,7);tails=d['tails'].reshape(-1,4,3)
    # Same shared model; compare direct optimized score versus predicted margin per explicit backup.
    target=np.c_[y[:,0:4],np.maximum(tails[:,:,0],tails[:,:,1])]
    model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,max_features=.85,random_state=53,n_jobs=4)
    model.fit(x,target);joblib.dump(model,ROOT/'model.joblib',compress=3);return model
def prediction(model,s,h):
    x=feature(s,h);return model.predict(x)
def metrics(d,pred):
    y=d['y'];valid=d['valid'];tail=np.maximum(d['tails'][...,0],d['tails'][...,1]);q=pred[...,2];r=pred[...,3];w=pred[...,4:].min(2)
    mask=np.repeat(valid[:,None],7,1);im=y[...,2]<=0;rec=y[...,3]<=0;true_backup=tail<=0
    out={'contexts':len(valid),'safe_initial':int(valid.sum()),'contacts_present':int(np.sum((y[...,6]>0)&mask))}
    for name,p in [('immediate',q),('direct_recovery',r),('explicit_witness',w)]:
        accepts=(p<=0)&mask
        out[name]={'accepted':int(accepts.sum()),'false_immediate':int((accepts&~im).sum()),'false_recovery':int((accepts&~rec).sum()),'recovery_available':int((rec&mask).sum())}
        if name=='explicit_witness':
            i=np.argmin(pred[...,4:],2);a=np.arange(len(y))[:,None];b=np.arange(7)[None,:]
            out[name]['chosen_witness_invalid']=int((accepts&~true_backup[a,b,i]).sum())
    ai=im&mask
    out['true_immediate_safe']=int(ai.sum());out['true_immediate_safe_without_backup']=int((ai&~rec).sum());out['immediate_safe_zero_tail_invalid']=int((ai&(y[...,5]>0)).sum())
    return out
def paired_metrics(d):
    a=np.maximum(d['tails_a'][...,0],d['tails_a'][...,1]);b=np.maximum(d['tails_b'][...,0],d['tails_b'][...,1])
    lower=np.maximum(a.min(2),b.min(2));upper=np.maximum(a,b).min(2)
    assert np.all(upper>=lower-1e-12)
    v=d['valid'][:,None];eligible=(lower<=0)&v;gap=(upper>0)&eligible
    return dict(contexts=len(v),safe_initial=int(v.sum()),individually_recoverable_actions=int(eligible.sum()),incompatible_actions=int(gap.sum()),contexts_with_witness_conflict=int(gap.any(1).sum()),common_recoverable_actions=int(((upper<=0)&v).sum()),max_gap=float((upper-lower)[v.repeat(7,1)].max()),mean_gap=float((upper-lower)[v.repeat(7,1)].mean()))
def choose(y,g,arm):
    # Same endpoint/velocity scoring for all arms; risk prediction is the experimental variable.
    score=abs(y[:,0]-g)+.035*abs(y[:,1])
    r=y[:,2] if arm in ('immediate','exact_immediate') else y[:,3] if arm in ('direct','exact_recovery') else y[:,4:].min(1)
    valid=r<=0
    if valid.any():return int(np.argmin(np.where(valid,score,np.inf))),True
    return 5,False # explicit active brake, not assumed safe
MODELS=None
def closed(arg):
    seed,dom,arm=arg;rng=np.random.default_rng(seed);order=rng.permutation(3)
    pars=[params(seed+10+i,dom,int(i)) for i in order];schedule=[0,0,1,1,0,0,2,2]
    # Here weak_pad weakens both; paired audit has asymmetric faults.
    m=make(pars[0]);d=init(m,rng.uniform(-.025,.025));h=[]
    for _ in range(2):
        old=obs(d);r,c,w,_=macro(m,d,0);h.append(np.r_[old,0,obs(d),r,c,w])
    signs=np.array([1,-1,1,-1,1,-1,1,-1])*rng.choice([-1,1])
    goals=signs*rng.uniform(.085,.11,8)
    model=None if arm.startswith('exact') else joblib.load(ROOT/'model.joblib')
    if model:model.n_jobs=1
    rec=[];traces=[];stages=[];oracle=[]
    for j,g in enumerate(goals):
        if j in [2,4,6]:m=make(pars[schedule[j]]);d=transfer(m,d)
        for k in range(8):
            s=obs(d);hist=np.array(h[-1:]);eligible=True
            if k>=6:
                a=5;pred=np.full((7,8),np.nan)
            elif arm.startswith('exact'):
                # Immediate reference has same candidate set; no extra tail planning computation.
                if arm=='exact_immediate':
                    pred=np.full((7,8),np.nan)
                    for a in ACTIONS:
                        n=clone(d);r,c,w,_=macro(m,n,a);pred[a,:3]=[n.qpos[0],n.qvel[0],r]
                else:
                    y,b=branches(m,d);pred=np.c_[y[:,:4],np.maximum(b[...,0],b[...,1])]
                a,eligible=choose(pred,g,arm)
            else:
                pred=prediction(model,s,hist);a,eligible=choose(pred,g,arm)
            r,c,w,tr=macro(m,d,a,True);n=obs(d);h.append(np.r_[s,a,n,r,c,w]);traces.append(tr)
            rec.append(np.r_[j,k,a,eligible,s,n,r,c,w,pred[a],g])
            oracle.append(pred)
        rr=np.array(rec[-8:]);e=abs(d.qpos[0]-g);velocity=abs(d.qvel[0]);risk=(rr[:,20]>0).any()
        stages.append([e,velocity,risk,e<=.045 and velocity<=.08 and not risk])
    path=ROOT/'closed'/dom/arm;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'{seed}.npz',records=rec,traces=traces,stages=stages,params=pars,schedule=schedule,goals=goals,initial=rec[0][4],predictions=oracle)
    return seed,dom,arm
def run():
    train=generate('train',[(1100000+i,'ID') for i in range(P['source_training'])],context,KEYS)
    model=fit(train)
    cal=generate('cal',[(1200000+i,'ID') for i in range(P['source_calibration'])],context,KEYS)
    result={}
    for c in ['cal']+COHORTS:
        d=cal if c=='cal' else generate(c,[(1300000+i,c) for i in range(P['test_contexts_each'])],context,KEYS)
        pp=np.array([prediction(model,s,h[None]) for s,h in zip(d['state'],d['history'])]);np.save(ROOT/(c+'_pred.npy'),pp)
        result[c]=metrics(d,pp)
    d=generate('paired',list(range(1400000,1400000+P['paired_contexts'])),pair,['seed','state','history','params_a','params_b','y_a','y_b','tails_a','tails_b','valid'])
    result['paired']=paired_metrics(d)
    (ROOT/'offline_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    jobs=[(1500000+i,c,a) for c in COHORTS for i in range(12) for a in ['immediate','direct','witness','exact_immediate','exact_recovery']]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(closed,jobs,chunksize=1)):
            if i%12==0:print('closed',i+1,r,flush=True)
    print('complete',len(jobs),flush=True)
if __name__=='__main__':run()
