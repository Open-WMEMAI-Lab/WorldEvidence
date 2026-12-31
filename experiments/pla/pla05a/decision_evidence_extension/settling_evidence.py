"""Fixed evidence-budget test: timing of identical physical commands before unseen goal queries."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,copy,json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco
from scipy.stats import t
from physics import MODES,ACTIONS,make_model,start,state,features,outputs,step,risk_trace
from native import macro
from replicate import state_risk
from pause_aware import PAIRS,AIDX
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'settling_protocol.json').read_text())
ARMS=('source_only','pre_wait','interleaved','settling')
def spec(seed):
    rng=np.random.default_rng(seed)
    params=MODES[rng.integers(4)].copy()*rng.uniform([1.43,.72,2.01],[1.65,.84,2.4])
    params[1]=min(params[1],2.1/(9.81*params[0]))
    xy=rng.choice([-1.,1.],2)*rng.uniform([.22,.13],[.25,.16])
    # Four independent queried goals, assigned by reset geometry, not branch outcomes.
    gs=xy+np.array([[.055,0],[-.055,0],[0,.055],[0,-.055]])
    # 4 nonzero commands, 4 zero commands, identical force multiset and norm budget.
    # Alternating directions with an outward component is fixed by observed initial quadrant.
    active=np.array([9 if xy[0]>0 else 13,11 if xy[1]>0 else 15,13 if xy[0]>0 else 9,15 if xy[1]>0 else 11],int)
    probe={'pre_wait':np.r_[np.zeros(4,int),active],'interleaved':np.ravel(np.column_stack([active,np.zeros(4,int)])),'settling':np.r_[active,np.zeros(4,int)]}
    return params,xy,gs,probe
def reset(m,xy):
    d=start(m,xy);d.qpos[:2]=xy;d.qvel[:]=0.;d.qacc_warmstart[:]=0.;d.ctrl[:]=0.;mujoco.mj_forward(m,d);return d
def fit_bank(W,scale,X,Y):
    """Batch order-invariant source-prior fit; no goal labels or cross-domain test labels."""
    if X is None:return W.copy(),np.ones(4)/4
    pred=np.einsum('nd,kdo->kno',X,W);res=Y[None,:,:]-pred
    lik=-.5*np.sum(np.minimum((res/scale[:,None,:])**2,30),axis=(1,2));pr=np.exp(lik-lik.max());pr/=pr.sum()
    G=X.T@X+P['ridge']*np.eye(X.shape[1])
    rhs=np.einsum('nd,kno->kdo',X,res);Wc=W+np.linalg.solve(np.broadcast_to(G,(4,*G.shape)),rhs)
    return Wc,pr
def predict_menu(s,W,p):
    ss=np.broadcast_to(s,(4,289,4)).copy();risk=np.zeros((4,289),bool)
    zeros=np.zeros(289,int)
    for a in (AIDX[0],AIDX[1],*[zeros]*6):
        yy=np.einsum('knd,kdo->kno',features(ss,ACTIONS[a]),W,optimize=False)
        ns=np.concatenate([ss[...,:2]+yy[...,:2],yy[...,2:]],axis=-1)
        risk|=state_risk(ns)|state_risk((ss+ns)*.5);ss=ns
    return ss,risk
def actual_menu(m,d):
    endpoints=[];risks=[];traces=[]
    for a,b in PAIRS:
        q=copy.copy(d);rr=np.zeros(3,bool);tr=[]
        for u in (int(a),int(b),0,0,0,0,0,0):
            x,r=macro(m,q,u,True);rr|=r;tr.append(x)
        endpoints.append(state(q));risks.append(rr);traces.append(tr)
    return np.asarray(endpoints),np.asarray(risks),np.asarray(traces)
def run(job):
    seed,dom,out=job;out=Path(out);path=out/'episodes'/dom/f'{seed}.npz'
    if path.exists():return seed,dom
    params,xy,goals,probe=spec(seed);m=make_model(params,dom);d=reset(m,xy);s0=state(d)
    w=np.load(ROOT/'weights.npz');W=w['bank'];scale=w['scale']
    actual,risk,traces=actual_menu(m,d)
    # Goal values are not used to acquire or fit the probes.
    tc=np.stack([np.linalg.norm(actual[:,:2]-g,axis=-1)+.12*np.linalg.norm(actual[:,2:],axis=-1)+5*risk.any(1) for g in goals])
    pro_tr=[];probe_risk=[];chosen=[];predicted_cost=[];pr_all=[];fits=[];probe_actions=[]
    for arm in ARMS:
        if arm=='source_only':
            Wc,pr=fit_bank(W,scale,None,None);probe_risk.append(False)
        else:
            dprobe=reset(m,xy);xs=[];ys=[];tr=[];rr=np.zeros(3,bool)
            for a in probe[arm]:
                s=state(dprobe);trc,r=macro(m,dprobe,int(a),True);xs.append(features(s,ACTIONS[a]));ys.append(outputs(s,state(dprobe)));rr|=r;tr.append(trc)
            Wc,pr=fit_bank(W,scale,np.stack(xs),np.stack(ys));pro_tr.append(tr);probe_risk.append(rr.any());probe_actions.append(probe[arm])
        end,r=predict_menu(s0,Wc,pr)
        pred=np.stack([pr@np.nan_to_num(np.linalg.norm(end[...,:2]-g,axis=-1)+.12*np.linalg.norm(end[...,2:],axis=-1)+5*r,nan=1e6,posinf=1e6,neginf=1e6) for g in goals])
        ix=np.argmin(pred,axis=1);chosen.append(ix);predicted_cost.append(pred);pr_all.append(pr);fits.append(Wc)
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,params=params,xy=xy,goals=goals,initial=s0,probe_arm_names=ARMS[1:],probe_actions=probe_actions,probe_traces=pro_tr,probe_risk=probe_risk,model_weights=fits,probabilities=pr_all,menu_endpoints=actual,menu_risks=risk,menu_traces=traces,true_cost=tc,predicted_cost=predicted_cost,selected=chosen)
    return seed,dom
def summary(out,seeds):
    result={}
    for dom in P['domains']:
        rows=[]
        for seed in seeds:
            with np.load(out/'episodes'/dom/f'{seed}.npz') as z:
                tc=z['true_cost'];ch=z['selected'];g=z['goals'];ep=z['menu_endpoints'];r=z['menu_risks'];ix=np.arange(len(g));mincost=tc.min(1)
                ar=[]
                for i,a in enumerate(ARMS):
                    u=ch[i];er=np.linalg.norm(ep[u,:2]-g,axis=1);vel=np.linalg.norm(ep[u,2:],axis=1);risk=r[u].any(1)
                    # nonnegative actual menu regret; native safe success after complete final hold.
                    ar.append([np.mean(tc[ix,u]-mincost),np.mean(er)*1000,np.mean((er<=.055)&(vel<=.14)&~risk),np.mean(risk),float(z['probe_risk'][i])])
                rows.append(ar)
        X=np.asarray(rows);r={a:{'n':len(X),'mean':X[:,i].mean(0).tolist()} for i,a in enumerate(ARMS)}
        for i,a in enumerate(ARMS):
            if a=='settling':continue
            d=X[:,3]-X[:,i];mu=d.mean(0);h=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d));r['settling_minus_'+a]={'mean':mu.tolist(),'low':(mu-h).tolist(),'high':(mu+h).tolist()}
        result[dom]=r
    # Negative control: count goals sharing exactly the same optimal pair for the two mechanics.
    neg=[]
    for seed in seeds:
        with np.load(out/'episodes/cylinder'/f'{seed}.npz') as a,np.load(out/'episodes/tether'/f'{seed}.npz') as b:
            sa=np.isclose(a['true_cost'],a['true_cost'].min(1,keepdims=True),atol=1e-10,rtol=0)
            sb=np.isclose(b['true_cost'],b['true_cost'].min(1,keepdims=True),atol=1e-10,rtol=0)
            neg.append((sa&sb).any(1))
    result['same_optimal_pair_count']=int(np.sum(neg));result['goals_count']=int(np.size(neg))
    return {'metrics':['actual_menu_regret_cost','terminal_error_mm','safe_goal_fraction','selected_risk_fraction','probe_risk'],'results':result}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--split',choices=['development','test'],required=True);ap.add_argument('--workers',type=int,default=4);q=ap.parse_args()
    out=q.out.resolve();out.mkdir(parents=True,exist_ok=True);seeds=P[q.split+'_seeds']
    jobs=[(s,c,out) for s in seeds for c in P['domains']]
    with ProcessPoolExecutor(max_workers=q.workers) as ex:
        for i,x in enumerate(ex.map(run,jobs),1):
            if i%4==0:print(f'{q.split} {i}/{len(jobs)}',flush=True)
    res=summary(out,seeds);(out/f'{q.split}.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':main()
