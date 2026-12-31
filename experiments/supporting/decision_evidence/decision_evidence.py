"""Evaluate finite-menu decisions under partial observation in MuJoCo."""
import csv, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import mujoco
from physics_generator import build
HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'decision_protocol.json').read_text())
PAIRS=list(itertools.combinations(range(8),2))
MODES=['reset','first_endpoint','first_trajectory','both_trajectories','both_with_pusher']
EPS=P['epsilons_m']
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_protocol():
    for line in (HERE/'protocol_frozen.sha256').read_text().splitlines():
        h,n=line.split();assert digest(HERE/n)==h
    assert mujoco.__version__=='3.3.7'
def bound(x,y):
    # x,y: (goal, action), each row relative to regime-specific optimum.
    pure=np.maximum(x,y).min(axis=1)
    mixed=pure.copy()
    for i,j in itertools.combinations(range(x.shape[1]),2):
        di=x[:,i]-y[:,i];dj=x[:,j]-y[:,j]
        den=di-dj
        t=np.divide(-dj,den,out=np.full_like(den,np.nan),where=den!=0)
        ok=(t>=0)&(t<=1)
        cand=np.maximum(t*x[:,i]+(1-t)*x[:,j],t*y[:,i]+(1-t)*y[:,j])
        mixed[ok]=np.minimum(mixed[ok],cand[ok])
    return pure,mixed
def lp_check(x,y,pred):
    r=linprog([0.,0.,0.,0.,1.],A_ub=[[*x,-1.],[*y,-1.]],b_ub=[0.,0.],
       A_eq=[[1.,1.,1.,1.,0.]],b_eq=[1.],bounds=[(0,1)]*4+[(0,None)],method='highs')
    assert r.success and np.isclose(r.fun,pred,atol=1e-8), (r.message,r.fun,pred)
def stats(x):
    x=np.asarray(x,float);rng=np.random.default_rng(308999)
    b=x[rng.integers(0,len(x),(10000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),ci95=np.quantile(b,[.025,.975]).tolist(),n=len(x))
def run(seed):
    pth=HERE/'data'/f'{seed}.npz'
    if pth.exists():
        with np.load(pth,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    else:
        d=build(seed);np.savez_compressed(pth,**d)
    assert int(d['seed'])==seed
    np.testing.assert_allclose(d['factors'],d['physics_receipts'],atol=1e-12)
    s=d['support_qpos']; q=d['query_qpos']
    assert s.shape==(8,2,161,9) and q.shape==(8,4,161,9)
    assert np.isfinite(s).all() and np.isfinite(q).all()
    for z in [s,q]:assert np.array_equal(z[:,:,0],np.broadcast_to(z[0,0,0],z[:,:,0].shape))
    assert np.array_equal(np.sort(d['support_action'][0],axis=0),np.sort(d['support_action'][1],axis=0))
    obs=[s[:,0,0,2:5],s[:,0,[0,-1],2:5],s[:,0,::10,2:5],s[:,:,::10,2:5],s[:,:,::10,:5]]
    # Shapes: flatten observations with regime always first.
    obs=[z.reshape(8,-1) for z in obs]
    dist=np.array([[np.abs(z[i]-z[j]).max() for i,j in PAIRS] for z in obs])
    assert np.all(np.diff(dist,axis=0)>=-1e-12)
    xy=q[:,:,-1,2:4]
    goals=xy.reshape(32,2)
    losses=np.linalg.norm(xy[:,None,:,:]-goals[None,:,None,:],axis=-1)
    regrets=losses-losses.min(axis=-1,keepdims=True)
    pure=[];mixed=[]
    for pi,(i,j) in enumerate(PAIRS):
        a,b=bound(regrets[i],regrets[j])
        assert np.all(b>=-1e-12) and np.all(b<=a+1e-12)
        pure.append(a);mixed.append(b)
        if pi in [0,6,27]:
            for g in [0,15,31]:lp_check(regrets[i,g],regrets[j,g],b[g])
    pure=np.array(pure);mixed=np.array(mixed)
    assert np.all(mixed>=-1e-12)
    rows=[]
    for mi,mode in enumerate(MODES):
        previous=np.zeros(len(PAIRS),bool)
        for eps in EPS:
            mask=dist[mi]<=2*eps+1e-12
            assert np.all(~previous|mask);previous=mask
            z=mixed*mask[:,None]
            w=pure*mask[:,None]
            rows.append(dict(seed=seed,mode=mode,eps_m=eps,ambiguous_pairs=int(mask.sum()),
               ambiguity_fraction=float(mask.mean()),decision_ambiguous_pairs=int(np.sum(mask&(mixed.max(1)>1e-9))),
               decision_ambiguity_fraction=float(np.mean(mask&(mixed.max(1)>1e-9))),
               mean_pair_goal_mixed_regret_m=float(z.mean()),worst_pair_goal_mixed_regret_m=float(z.max()),
               worst_pair_goal_pure_regret_m=float(w.max())))
    # Sensitivity tables are reproduced from all pair and goal values.
    np.savez_compressed(HERE/'metrics'/f'{seed}.npz',dist=dist,query_xy=xy,
      goals=goals,losses=losses,regrets=regrets,pure=pure,mixed=mixed,pairs=np.array(PAIRS),
      support_contact=(d['support_contacts'].sum(-1)>0),query_contact=(d['query_contacts'].sum(-1)>0),
      source_sha256=digest(pth))
    return rows
def main():
    check_protocol()
    for d in ['data','metrics']: (HERE/d).mkdir(exist_ok=True)
    rows=[]
    for seed in P['seeds']:
        rows.extend(run(seed));print('EXECUTED',seed,flush=True)
    assert len(rows)==len(P['seeds'])*len(MODES)*len(EPS)
    with (HERE/'context_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    keys=['ambiguity_fraction','decision_ambiguity_fraction','mean_pair_goal_mixed_regret_m','worst_pair_goal_mixed_regret_m','worst_pair_goal_pure_regret_m']
    agg=[]
    for m in MODES:
        for e in EPS:
            sub=[r for r in rows if r['mode']==m and r['eps_m']==e]
            assert len(sub)==len(P['seeds'])
            agg.append(dict(mode=m,eps_m=e,**{k:stats([r[k] for r in sub]) for k in keys}))
    result=dict(status='complete',contexts=len(P['seeds']),simulator_trajectories=48*len(P['seeds']),
      evaluated_pair_goal_cells=28*32*len(P['seeds']),solver_crosschecks=9*len(P['seeds']),
      protocol_sha256=digest(HERE/'decision_protocol.json'),primary=next(r for r in agg if r['mode']=='both_trajectories' and r['eps_m']==.005),all=agg)
    (HERE/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='all'},indent=2))
if __name__=='__main__':main()
