"""Independent recomputation of all decisions and a fixed physical replay subset."""
import hashlib,json
import numpy as np,pandas as pd,joblib
from gen_asym import ROOT,load,inputs,target,GOALS,goal_cost,config,yaw_obs,measured
from physics_asym import model,initial,N
from direct_replay import run
from eval_asym import preds,ci
checks=0
def check(x):
    global checks
    a=np.asarray(x)
    assert a.all()
    checks+=a.size
def close(a,b,tol=1e-12):
    check(np.abs(np.asarray(a)-np.asarray(b))<=tol)
models={p.stem:joblib.load(p) for p in sorted((ROOT/'models').glob('*.joblib'))}
old=[joblib.load(ROOT.parent/'models'/f'paired_mlp_{s}.joblib') for s in [21,22,23]]
receipts=json.loads((ROOT/'fit_receipts.json').read_text())
names=json.loads((ROOT/'prediction_names.json').read_text())
records=pd.read_csv(ROOT/'decisions.csv').set_index(['seed','model','hidden','goal_index'])
bounds=pd.read_csv(ROOT/'bounds.csv').set_index(['seed','goal_index'])
m=pd.read_csv(ROOT/'context_metrics.csv').set_index(['seed','model'])
pstore=np.load(ROOT/'predictions.npz',allow_pickle=False)
raw={};rollouts=0;replays=0;decisions=0;contexts=0
for split in ['train','dev','ID','OOD']:
    ds=list(load(split))
    for i,d in enumerate(ds):
        contexts+=1;seed=int(d['seed']);par,off,act=config(seed,split)
        check(d['params']==par);check(d['offsets']==off);check(d['actions']==act)
        check(d['prior'][0]==d['prior'][1])
        check(np.sign(d['cal_state'][:,-1,4])==[-1,1])
        check(np.sign(d['yaw_obs'][:,-1])==[-1,1])
        ma,fr,wi,com=par
        rollouts+=2+2*len(off)*len(act)
        if split=='train':
            check(hashlib.sha256((ROOT/'data/train'/f'{seed}.npz').read_bytes()).hexdigest()==receipts['train_hashes'][str(seed)])
        for s,sign in enumerate([-1,1]):
            pm=model(ma,fr,wi,sign*com,0);start,warm=initial(pm)
            cs=d['cal_state'][s];ce=d['cal_sensor'][s]
            close(np.sum(abs(ce[:,0]*np.diff(np.r_[start[5],cs[:,5]]))),d['cal_work'][s]);check(ce[:,1].max()==d['cal_peak'][s])
            check(measured(seed,cs,d['cal_work'][s],d['cal_peak'][s])==d['prior'][s])
            check(yaw_obs(seed,cs)==d['yaw_obs'][s])
            if i in [0,len(ds)//2]:
                q,e,wo,pe=run(pm,start,warm,.06)
                check(q==cs);check(e==ce);check(wo==d['cal_work'][s]);check(pe==d['cal_peak'][s]);replays+=1
                for j in [0,len(off)//2,len(off)-1]:
                    pm=model(ma,fr,wi,sign*com,off[j]);start,warm=initial(pm)
                    for a in [0,len(act)//4,len(act)//2,len(act)-1]:
                        q,e,wo,pe=run(pm,start,warm,act[a])
                        check(q[-1]==d['query_end'][s,j,a]);check(wo==d['query_work'][s,j,a]);check(pe==d['query_peak'][s,j,a]);replays+=1
                        key=f'{seed}_{s}_{j}_{a}';raw[key+'_state']=q;raw[key+'_sensor']=e
        if split not in ['ID','OOD']:continue
        Y=target(d);truth=goal_cost(Y,GOALS).reshape(2,-1,3)
        oracle=truth.min(1);regret=truth-oracle[:,None,:];bound=regret.mean(0).min(0)
        close(bounds.loc[seed].blind_bound_m.to_numpy(),bound)
        actual=preds(d,models,old);saved=pstore[str(seed)]
        check(list(actual)==names)
        for model_index,name in enumerate(names):
            q=saved[model_index];close(q,actual[name],1e-10)
            a=goal_cost(q,GOALS).reshape(2,-1,3).argmin(1)
            if name.startswith('blind') or name.startswith('symmetric'):
                check(a[0]==a[1])
            err=np.take_along_axis(truth,a[:,None,:],axis=1)[:,0,:]
            rg=err-oracle
            if name.startswith('blind') or name.startswith('symmetric'):check(rg.mean(0)+1e-12>=bound)
            oo,aa=np.unravel_index(a,(len(off),len(act)))
            r=records.loc[(seed,name)].sort_index()
            check(r.offset_index.to_numpy()==oo.ravel());check(r.action_index.to_numpy()==aa.ravel())
            close(r.error.to_numpy(),err.ravel());close(r.oracle.to_numpy(),oracle.ravel());close(r.regret.to_numpy(),rg.ravel())
            check(r.success.to_numpy()==(err.ravel()<=.010))
            close(r.work.to_numpy(),Y[np.arange(2)[:,None],oo,aa,3].ravel())
            close(r.peak.to_numpy(),Y[np.arange(2)[:,None],oo,aa,4].ravel())
            close(m.loc[(seed,name),'regret_mm'],rg.mean()*1000);close(m.loc[(seed,name),'success'],(err<=.010).mean())
            decisions+=6
    print(split,len(ds),checks,replays,flush=True)
assert len(records)==decisions
res=json.loads((ROOT/'results.json').read_text())
for split in ['ID','OOD']:
    q=m[m.split==split]
    x=q.xs('blind_mlp',level='model').regret_mm-q.xs('angular_mlp',level='model').regret_mm
    cc=ci(x.to_numpy())
    close(cc['mean'],res['contrasts'][split]['mean']);close(cc['ci'],res['contrasts'][split]['ci'])
    close(cc['p'],res['contrasts'][split]['p'])
np.savez_compressed(ROOT/'replay_raw.npz',**raw)
out=dict(contexts=contexts,rollouts=rollouts,integration_steps=rollouts*N,assertions=checks,exact_replays=replays,decisions=decisions,all_prediction_arrays_recomputed=True)
(ROOT/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
