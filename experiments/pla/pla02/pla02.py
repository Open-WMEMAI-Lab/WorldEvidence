"""Evaluate PLA-02 physical mechanism validity using NumPy on CPU."""
from __future__ import annotations
import argparse,csv,hashlib,json,platform
from pathlib import Path
import numpy as np

METHODS=("population","reset","recent","pooled","joint_memory","component_memory","placebo_component","oracle")

def gain(domain,p,t):
    p=np.asarray(p)
    if domain=="coupled_spring":
        return np.sin(np.sqrt(p)*t)/np.sqrt(p)
    if domain=="coupled_viscous":
        return -np.expm1(-p*t)/p
    raise ValueError(domain)

def pos_gain(domain,p,t):
    if domain=="coupled_spring":
        return (1-np.cos(np.sqrt(p)*t))/p
    if domain=="coupled_viscous":
        return t/p+np.expm1(-p*t)/p**2
    raise ValueError(domain)

def limits(d):
    return (2.,18.) if d=="coupled_spring" else (.5,5.)

def alternative(rng,d,p,t,min_gap):
    lo,hi=limits(d); x=rng.uniform(lo,hi,p.shape)
    for _ in range(10000):
        bad=np.abs(gain(d,x,t)-gain(d,p,t))<min_gap
        if not bad.any(): return x
        x=np.where(bad,rng.uniform(lo,hi,p.shape),x)
    raise RuntimeError("rejection sampling did not converge")

def generate(d,n,seed,cfg):
    rng=np.random.default_rng(seed);lo,hi=limits(d);t=cfg["dt_s"]
    a=rng.uniform(lo,hi,(n,2))
    b_alt=alternative(rng,d,a,t,cfg["min_changed_gain_gap"])
    changed=rng.integers(0,2,n); idx=np.arange(n)
    b=a.copy();b[idx,changed]=b_alt[idx,changed]
    # Public probe choice independent of the changed mode; return/alternate equiprobable.
    probe=rng.integers(0,2,n)
    c_alt=alternative(rng,d,a,t,cfg["min_changed_gain_gap"])
    c=a.copy(); c[idx,1-probe]=c_alt[idx,1-probe]
    angle=rng.uniform(-np.pi,np.pi,n)
    q=np.stack([np.cos(angle),-np.sin(angle),np.sin(angle),np.cos(angle)],axis=-1).reshape(n,2,2)
    # generate before any learner runs; common random numbers across branches and allocations
    z=rng.normal(size=(n,3,4,2))
    perm=rng.permutation(n)
    # Derangement without accidental matching of a row.
    shift=rng.integers(1,n); perm[perm.copy()]=np.roll(perm.copy(),shift)
    assert np.all(perm!=idx)
    return dict(a=a,b=b,c=c,changed=changed,probe=probe,q=q,z=z,perm=perm)

def actions(n,force,probe=None):
    if probe is None:
        return np.broadcast_to(np.array([[1,0],[-1,0],[0,1],[0,-1]])*force,(n,4,2)).copy()
    u=np.zeros((n,4,2));u[np.arange(n)[:,None],np.arange(4)[None,:],probe[:,None]]=np.array([1,-1,1,-1])*force
    return u

def physical(d,p,u,t,q):
    # Generalized masses are all 1 kg. World frame: Q diag(p) Q^T is SPD.
    # q columns known to learner; u are modal forces, initial x=v=0.
    x=pos_gain(d,p,t)[:,None,:]*u
    v=gain(d,p,t)[:,None,:]*u
    return np.einsum("nki,nji->nkj",x,q),np.einsum("nki,nji->nkj",v,q)

def measure(d,p,u,t,q,z,sigma):
    x,v=physical(d,p,u,t,q)
    # Isotropic Gaussian sensor noise in world frame. Positions clean, archived, not used.
    return x,v+sigma*z

def stats(u,v_world,q,sigma):
    v=np.einsum("nkj,nji->nki",v_world,q)
    # No hidden parameter or regime identity enters the learner.
    return (u**2).sum(axis=1)/sigma**2,(u*v).sum(axis=1)/sigma**2

def update(mu,var,s,b):
    vv=1/(1/var+s)
    mm=vv*(mu/var+b)
    # Marginal likelihood up to observation-dependent term common to prior components.
    ll=.5*(np.log(vv/var)+mm**2/vv-mu**2/var)
    return mm,vv,ll

def softmax(z,axis):
    e=np.exp(z-np.max(z,axis=axis,keepdims=True))
    return e/e.sum(axis=axis,keepdims=True)

def infer(method,prior_mu,prior_var,current,history,cfg,perm=None):
    s,b=current;n=s.shape[0]
    mu=np.broadcast_to(prior_mu,(n,2));var=np.broadcast_to(prior_var,(n,2))
    if method=="population":return mu,var
    if method=="reset" or not history:return update(mu,var,s,b)[:2]
    drift=cfg["memory_drift_sd"]**2
    if method=="recent":
        hm,hv,_=update(mu,var,*history[-1])
        return update(hm,hv+drift,s,b)[:2]
    if method=="pooled":
        return update(mu,var,s+sum(h[0] for h in history),b+sum(h[1] for h in history))[:2]
    if method not in ("joint_memory","component_memory","placebo_component"):raise ValueError(method)
    ms=[mu];vs=[var]
    for h in history:
        hm,hv,_=update(mu,var,*h)
        if method=="placebo_component": hm=hm[perm];hv=hv[perm]
        ms.append(hm);vs.append(hv+drift)
    ms=np.stack(ms,axis=1);vs=np.stack(vs,axis=1)
    mm,vv,ll=update(ms,vs,s[:,None,:],b[:,None,:])
    p=cfg["memory_novel_weight"]
    lw=np.log(np.array([p]+[(1-p)/len(history)]*len(history)))[None,:]
    if method=="joint_memory":
        w=softmax(ll.sum(axis=2)+lw,axis=1)[...,None]
    else:
        w=softmax(ll+lw[...,None],axis=1)
    mean=(w*mm).sum(axis=1)
    variance=np.maximum(0,(w*(vv+mm**2)).sum(axis=1)-mean**2)
    return mean,variance

def fit_prior(d,cfg,di):
    rng=np.random.default_rng(cfg["seeds"]["train"]+100*di)
    n=cfg["contexts_per_domain"]["train"]
    p=rng.uniform(*limits(d),(n,2))
    q=np.broadcast_to(np.eye(2),(n,2,2))
    u=actions(n,cfg["force_N"])
    _,v=physical(d,p,u,cfg["dt_s"],q)
    g=(u*v).sum(axis=1)/(u*u).sum(axis=1)
    return g.mean(axis=0),g.var(axis=0,ddof=1)

def query_metrics(pred,var,truth,query_force):
    # Two nonzero pure-mode queries, squared terminal velocity error for each.
    err=(query_force*(pred-truth))**2
    # Approximate mixture coverage with a moment-matched normal distribution.
    covered=(np.abs(pred-truth)<=1.96*np.sqrt(var)+1e-14).astype(float)
    # Mixed force candidate menu, one-step target independent of true mechanism.
    ang=np.arange(8)*np.pi/4
    menu=query_force*np.vstack([np.zeros((1,2)),np.stack([np.cos(ang),np.sin(ang)],axis=1)])
    goals=np.array([[.35,0.],[-.35,0.],[0.,.35],[0.,-.35],[.25,.25],[-.25,.25],[.25,-.25],[-.25,-.25]])
    y=pred[:,None,:]*menu[None,:,:]
    yt=truth[:,None,:]*menu[None,:,:]
    cost=((y[:,None,:,:]-goals[None,:,None,:])**2).sum(axis=-1)
    truecost=((yt[:,None,:,:]-goals[None,:,None,:])**2).sum(axis=-1)
    chosen=np.argmin(cost,axis=-1)
    realized=np.take_along_axis(truecost,chosen[...,None],axis=-1)[...,0]
    regret=np.maximum(0,realized-truecost.min(axis=-1)).mean(axis=1)
    return err,covered,regret

def ci(x,rng,draws):
    # Stratified bootstrap; rows = domains, columns = independent contexts.
    x=np.asarray(x);out=np.zeros(draws)
    for d in x:
        out+=d[rng.integers(0,len(d),size=(draws,len(d)))].mean(axis=1)/len(x)
    return {"mean":float(x.mean()),"ci95":np.quantile(out,[.025,.975]).tolist(),"n_contexts":int(x.size)}

def evaluate(cfg,split,out,protocol_hash=None):
    n=cfg["contexts_per_domain"][split];t=cfg["dt_s"];force=cfg["force_N"];qf=cfg["query_force_N"]
    out.mkdir(parents=True,exist_ok=True);rows=[];detail=[];diagnostics=[];per={}
    for di,d in enumerate(cfg["domains"]):
        c=generate(d,n,cfg["seeds"][split]+100*di,cfg)
        prior_mu,prior_var=fit_prior(d,cfg,di)
        q=c["q"];idx=np.arange(n);u=actions(n,force);us=actions(n,force,c["probe"])
        assert np.array_equal(u.sum(axis=1),us.sum(axis=1))
        np.testing.assert_array_equal((u*u).sum(axis=(1,2)),(us*us).sum(axis=(1,2)))
        a,b,alt=c["a"],c["b"],c["c"]
        ga,gb,gc=[gain(d,p,t) for p in (a,b,alt)]
        assert np.all(ga[idx,1-c["changed"]]==gb[idx,1-c["changed"]])
        assert np.all(ga[idx,c["probe"]]==gc[idx,c["probe"]])
        assert np.all(np.abs(ga[idx,1-c["probe"]]-gc[idx,1-c["probe"]])>=cfg["min_changed_gain_gap"])
        # Both position AND velocity sparse observations must be identical, not just gains.
        for xa,xc in zip(physical(d,a,us,t,q),physical(d,alt,us,t,q)):np.testing.assert_array_equal(xa,xc)
        floor=(qf*(ga-gc))**2/4
        public={"q":q,"balanced_actions":u,"sparse_actions":us}
        private={"a":a,"b":b,"alternate":alt,"changed_mode":c["changed"],"probe_mode":c["probe"],"noise":c["z"],"placebo_permutation":c["perm"]}
        for nv in cfg["noise_velocity_sd_mps"]:
            h=[]
            for k,p in enumerate((a,b)):
                x,v=measure(d,p,u,t,q,c["z"][:,k],nv)
                public[f"history_{k}_x_{nv}"]=x;public[f"history_{k}_v_{nv}"]=v
                h.append(stats(u,v,q,nv))
            records=[("stage1","partial_change","balanced",gb,u,h[1],h[:1])]
            for design,uu in [("sparse",us),("balanced",u)]:
                for branch,p,g in [("return",a,ga),("alternate",alt,gc)]:
                    x,v=measure(d,p,uu,t,q,c["z"][:,2],nv)
                    public[f"stage2_{branch}_{design}_x_{nv}"]=x
                    public[f"stage2_{branch}_{design}_v_{nv}"]=v
                    records.append(("stage2",branch,design,g,uu,stats(uu,v,q,nv),h))
                if design=="sparse":
                    np.testing.assert_array_equal(public[f"stage2_return_sparse_v_{nv}"],public[f"stage2_alternate_sparse_v_{nv}"])
            pred_sparse={}
            for stage,branch,design,truth,uu,current,hist in records:
                for m in METHODS:
                    pred,var=(truth,np.zeros_like(truth)) if m=="oracle" else infer(m,prior_mu,prior_var,current,hist,cfg,c["perm"])
                    if not np.isfinite(pred).all() or not np.isfinite(var).all():raise AssertionError("nonfinite")
                    err,coverage,regret=query_metrics(pred,var,truth,qf)
                    if stage=="stage2" and design=="sparse":
                        if branch=="return":pred_sparse[m]=(pred.copy(),err.copy())
                        elif m!="oracle":
                            old,olde=pred_sparse[m]
                            np.testing.assert_array_equal(old,pred)
                            assert np.all((olde+err)/2+1e-12>=floor)
                    if m=="oracle": assert not np.any(err) and np.max(regret)<1e-14
                    key=(d,nv,stage,branch,design,m);per[key]=err.mean(axis=1)
                    groups={"all":np.ones((n,2),bool)}
                    if stage=="stage1":
                        changed_mask=np.eye(2,dtype=bool)[c["changed"]]
                        groups.update(changed=changed_mask,preserved=~changed_mask)
                    else:
                        probed_mask=np.eye(2,dtype=bool)[c["probe"]]
                        groups.update(reference_probe_mode=probed_mask,other_mode=~probed_mask)
                    for group,mask in groups.items():
                        rows.append(dict(domain=d,noise=nv,stage=stage,branch=branch,design=design,method=m,group=group,
                            effect_mse=float(err[mask].mean()),coverage95=float(coverage[mask].mean()),
                            mean_interval_width_mps=float((3.92*qf*np.sqrt(var))[mask].mean()),
                            mean_regret_m2_s2=float(regret.mean()) if group=="all" else "",n_contexts=n))
                    for j in range(n):
                        detail.append((d,nv,stage,branch,design,m,j,*err[j],*coverage[j],regret[j]))
            diagnostics.append(dict(domain=d,noise=nv,paired_sparse_floor_mean=float(floor.mean()),unprobed_only_floor=float(floor[idx,1-c["probe"]].mean()),
                min_nonzero_gain_difference=float(np.abs(ga[idx,1-c["probe"]]-gc[idx,1-c["probe"]]).min()),same_observation_sparse=True,
                same_signed_force=True,same_squared_force=True,probes=4))
        np.savez_compressed(out/f"{split}_{d}_observations.npz",**public)
        np.savez_compressed(out/f"{split}_{d}_EVALUATOR_ONLY.npz",**private)
    rng=np.random.default_rng(cfg["seeds"]["bootstrap"])
    contrasts=[]
    for nv in cfg["noise_velocity_sd_mps"]:
        for l,r in [("joint_memory","component_memory"),("reset","component_memory"),("recent","component_memory"),("pooled","component_memory"),("placebo_component","component_memory")]:
            for design in ["both","sparse","balanced"]:
                for branch in ["both","return","alternate"]:
                    dd=["sparse","balanced"] if design=="both" else [design]
                    bb=["return","alternate"] if branch=="both" else [branch]
                    vals=np.stack([np.mean([per[d,nv,"stage2",b,a,l]-per[d,nv,"stage2",b,a,r] for b in bb for a in dd],axis=0) for d in cfg["domains"]])
                    contrasts.append(dict(noise=nv,contrast=f"{l} minus {r}",design=design,branch=branch,**ci(vals,rng,cfg["bootstrap_draws"])))
        for m in METHODS[:-1]:
            vals=np.stack([np.mean([per[d,nv,"stage2",b,"sparse",m]-per[d,nv,"stage2",b,"balanced",m] for b in ["return","alternate"]],axis=0) for d in cfg["domains"]])
            contrasts.append(dict(noise=nv,contrast=f"{m}: sparse minus balanced",design="paired",branch="both",**ci(vals,rng,cfg["bootstrap_draws"])))
    primary=next(r for r in contrasts if r["noise"]==cfg["primary_noise"] and r["contrast"]=="joint_memory minus component_memory" and r["design"]=="both" and r["branch"]=="both")
    def write_csv(path,header,data):
        with path.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(header);w.writerows(data)
    write_csv(out/f"{split}_metrics.csv",list(rows[0]),[list(r.values()) for r in rows])
    write_csv(out/f"{split}_context_metrics.csv",["domain","noise","stage","branch","design","method","context","mode0_mse","mode1_mse","coverage0","coverage1","regret"],detail)
    res=dict(split=split,primary=primary,contrasts=contrasts,diagnostics=diagnostics,n_contexts=n*len(cfg["domains"]),
        protocol_sha256=protocol_hash,
        environment={"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()})
    (out/f"{split}_results.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    return res

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=Path(__file__).with_name("protocol.json"));p.add_argument("--out",type=Path,default=Path("results"));p.add_argument("--split",choices=["dev","test"],default="test");a=p.parse_args()
    cfg=json.loads(a.config.read_text());r=evaluate(cfg,a.split,a.out,hashlib.sha256(a.config.read_bytes()).hexdigest());print(json.dumps(r["primary"],indent=2))
if __name__=="__main__":main()
