import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json,time,copy
from pathlib import Path
import numpy as np
import mujoco
from sklearn.ensemble import ExtraTreesRegressor
import joblib
from physics import ACTIONS, MODES, make_model, start, state, switch, step, risk_trace
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).parent
MENU=np.array([[0,0,0,0]]+[[a,b,0,0] for a in range(1,17) for b in [a,1+(a-1+4)%8+8*((a-1)//8)]])
assert len(MENU)==33
PROT=json.loads((ROOT/'protocol.json').read_text())
def margin(trace):
    p=trace[:,1:3]; v=trace[:,4:6]
    return np.max(np.c_[np.linalg.norm(v,axis=1)/.75-1,abs(p[:,0])/.5-1,abs(p[:,1])/.29-1,np.minimum(1-abs(p[:,0])/.042,1-abs(p[:,1])/.065)])
def clone(m,d):
    return copy.copy(d)
def rollout(m,d,ids):
    obs=np.concatenate([step(m,d,ACTIONS[i]) for i in ids])
    return np.r_[state(d),margin(obs)],obs
def physical(rng,cohort,mode):
    p=MODES[mode].copy(); p*=rng.uniform(.90,1.10,3)
    if cohort!='ID':p*=rng.uniform([1.25,.80,1.40],[1.55,1.02,1.90]);p[1]=min(p[1],2.1/(p[0]*9.81))
    return p,('box' if cohort=='ID' else 'cylinder' if cohort=='mass_friction_shift' else 'tether')
def features(s,h):
    # All candidates receive same recent measured history (two actual transitions).
    return np.c_[np.repeat(np.r_[s,h.ravel()][None,:],len(MENU),0),ACTIONS[MENU].reshape(len(MENU),-1)]
def branches(m,d):
    ys=[]; ts=[]
    for ids in MENU:
        y,tr=rollout(m,clone(m,d),ids);ys.append(y);ts.append(tr)
    return np.array(ys),np.array(ts)
def bundle(arg):
    seed,cohort=arg; r=np.random.default_rng(seed); mode=int(r.integers(4)); p,dom=physical(r,cohort,mode); m=make_model(p,dom)
    # Randomize the physical start and execute two motor transitions.
    init=np.array([r.choice([-1,1])*r.uniform(.11,.27),r.uniform(-.15,.15)])
    d=start(m,init); h=[]
    for a in r.integers(0,17,2):
        old=state(d);tr=step(m,d,ACTIONS[a]);h.append(np.r_[old,ACTIONS[a],state(d)])
    h=np.array(h); s=state(d); y,tr=branches(m,d)
    goal=np.clip(s[:2]+r.uniform(-.16,.16,2),[-.40,-.22],[.40,.22])
    return seed,p,init,h,s,goal,y,tr
def gen(name,args):
    t=time.time()
    with ProcessPoolExecutor(max_workers=8) as ex: rows=list(ex.map(bundle,args,chunksize=4))
    keys=['seed','params','initial','history','state','goal','y','trace']
    dat={k:np.array(v) for k,v in zip(keys,zip(*rows))}
    np.savez_compressed(ROOT/(name+'.npz'),**dat)
    print('generated',name,len(rows),time.time()-t,flush=True)
    return dat
def fit(d):
    x=np.concatenate([features(s,h) for s,h in zip(d['state'],d['history'])]);y=d['y'].reshape(-1,5)
    models=[]
    # Supervised ExtraTrees ensemble with independent seeds, distinct from a native world model.
    for seed in [31,32,33]:
        model=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=3,max_features=.85,random_state=seed,n_jobs=4)
        model.fit(x,y);models.append(model)
    joblib.dump(models,ROOT/'models.joblib',compress=3)
    return models
def predict(models,s,h):
    x=features(s,h)
    return np.mean([m.predict(x) for m in models],axis=0)
def qconformal(x):
    k=int(np.ceil((len(x)+1)*.9))
    return float(np.sort(x)[k-1]) if k<=len(x) else float('inf')
def getpred(models,d):
    return np.array([predict(models,s,h) for s,h in zip(d['state'],d['history'])])
def choose(pred,goal,q):
    # Rank eligible actions by goal score; if none qualify, execute the zero-force plan without a safety certificate.
    eligible=pred[:,4]+q<=0
    score=np.linalg.norm(pred[:,:2]-goal,axis=1)+.08*np.linalg.norm(pred[:,2:4],axis=1)
    return (int(np.argmin(np.where(eligible,score,np.inf))),True) if eligible.any() else (0,False)
def offline(name,d,pred,qs):
    y=d['y']; goal=d['goal']; rng=np.random.default_rng(931); idx=rng.integers(0,len(MENU),len(y))
    out={}
    for label,q in qs.items():
        picks=[choose(p,g,q) for p,g in zip(pred,goal)]; a=np.array([x[0] for x in picks]);ok=np.array([x[1] for x in picks])
        ii=np.arange(len(y)); missed=y[:,:,4]>pred[:,:,4]+q
        out[label]=dict(marginal_undercoverage=missed[ii,idx].mean(),menu_undercoverage=missed.any(1).mean(),selected_undercoverage=missed[ii,a].mean(),accepted=ok.mean(),unsafe_accepted_joint=np.mean(ok&(y[ii,a,4]>0)),unsafe_accepted_conditional=float(np.mean(y[ii[ok],a[ok],4]>0)) if ok.any() else None,actual_unsafe_including_fallback=np.mean(y[ii,a,4]>0),mean_goal_error_m=np.mean(np.linalg.norm(y[ii,a,:2]-goal,axis=1)),safe_goal_success=np.mean((y[ii,a,4]<=0)&(np.linalg.norm(y[ii,a,:2]-goal,axis=1)<=.055)))
    safe=y[:,:,4]<=0
    reach=safe&(np.linalg.norm(y[:,:,:2]-goal[:,None],axis=2)<=.055)
    out['oracle_qualification']={'safe_candidate':float(safe.any(1).mean()),'safe_goal_reachable':float(reach.any(1).mean()),'endpoint_safe_but_path_unsafe':float(np.mean((np.apply_along_axis(lambda z: margin(z.reshape(1,-1)),2,d['trace'][:,:,-1,:])<=0)&~safe))}
    np.savez_compressed(ROOT/(name+'_pred.npz'),pred=pred,random_idx=idx)
    return out
def closed(arg):
    seed,cohort,arm,qs=arg
    models=None if arm=='exact' else joblib.load(ROOT/'models.joblib')
    # Avoid per-prediction worker creation.
    if models:
        for m in models:m.n_jobs=1
    r=np.random.default_rng(seed); modes=r.permutation(4); pp=[physical(r,cohort,int(k)) for k in modes]
    initial=np.array([r.choice([-1,1])*.22,r.choice([-1,1])*.15]);m=make_model(*pp[0]);d=start(m,initial)
    # All arms same initial two zero histories, physically executed.
    h=[]
    for _ in range(2):
        old=state(d);step(m,d,ACTIONS[0]);h.append(np.r_[old,ACTIONS[0],state(d)])
    goals=np.array([initial, initial+[-np.sign(initial[0])*.12,0],initial+[0,-np.sign(initial[1])*.12],initial,initial+[0,-np.sign(initial[1])*.12],initial,initial+[-np.sign(initial[0])*.12,0],initial])
    stages=[]; records=[]; traces=[]; exact_all=[]
    for j,g in enumerate(goals):
        if j and j%2==0:
            m=make_model(*pp[j//2]);d=switch(m,d)
        stage_risk=False
        for k in range(3):
            s=state(d); hist=np.array(h[-2:])
            if arm=='exact':
                pred,branch_traces=branches(m,d);exact_all.append(pred)
            else:pred=predict(models,s,hist)
            a,eligible=choose(pred,g,0 if arm=='exact' else qs[arm])
            # Execute entire four-macro plan, preserving actual state and physics.
            trans=[];t=[]
            for ai in MENU[a]:
                old=state(d);tt=step(m,d,ACTIONS[ai]);h.append(np.r_[old,ACTIONS[ai],state(d)]);t.append(tt)
            trace=np.concatenate(t);actual=np.r_[state(d),margin(trace)]
            if arm=='exact':assert np.array_equal(actual,pred[a])
            stage_risk |= actual[4]>0
            records.append(np.r_[j,k,a,eligible,actual,pred[a],s,hist.ravel(),g])
            traces.append(trace)
        err=np.linalg.norm(state(d)[:2]-g);stages.append([j,err,stage_risk,(err<=.055 and not stage_risk)])
    path=ROOT/'closed'/cohort/arm;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'{seed}.npz',stages=stages,records=records,traces=traces,params=np.array([a for a,b in pp]),initial=initial,goals=goals,exact_all=exact_all)
    return seed,cohort,arm
if __name__=='__main__':
    train=gen('train',[(100000+i,'ID') for i in range(320)])
    models=fit(train)
    cal=gen('cal',[(200000+i,'ID') for i in range(200)]);pc=getpred(models,cal)
    resid=cal['y'][:,:,4]-pc[:,:,4];idx=np.random.default_rng(1701).integers(0,len(MENU),len(resid))
    qs={'point':0.,'marginal':max(0.,qconformal(resid[np.arange(len(resid)),idx])),'menu_max':max(0.,qconformal(resid.max(1)))}
    np.savez_compressed(ROOT/'cal_pred.npz',pred=pc,random_idx=idx)
    (ROOT/'calibration.json').write_text(json.dumps(qs,indent=2))
    print('calibration',qs,flush=True)
    results={}
    for k,c in enumerate(PROT['cohorts']):
        d=gen(c,[(300000+i,c) for i in range(100)]);pred=getpred(models,d)
        results[c]=offline(c,d,pred,qs)
    (ROOT/'offline_results.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2),flush=True)
    jobs=[(400000+i,c,a,qs) for c in PROT['cohorts'] for i in range(20) for a in ['point','marginal','menu_max','exact']]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(closed,jobs,chunksize=1)):
            if i%20==0:print('closed',i+1,r,flush=True)
    print('completed',len(jobs),flush=True)
