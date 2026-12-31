"""Collect the NumPy physical-evidence pilot using the specified protocol."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
import numpy as np

G = 9.81
METHODS = ("population", "mean_residual", "ridge_residual", "memory_kernel", "local_ls", "oracle")
ARMS = ("none", "redundant", "informative", "crossed")

def make_contexts(domain, n, seed):
    """Rows: public F0, x0, v0; private a0, inverse masses of two worlds, omega of two worlds.
    Each independently sampled context contains two equally weighted hidden worlds.
    """
    rng = np.random.default_rng(seed)
    f0 = rng.uniform(3.5, 5.0, n)
    x0 = rng.uniform(-.2, .2, n)
    center = rng.uniform(.65, .9, n)
    delta = rng.uniform(.12, .24, n)
    beta = np.stack([center-delta, center+delta], axis=1)
    # Randomly exchange the hidden members of each pair (no fixed low/high index).
    beta = np.where(rng.integers(0, 2, (n,1)), beta, beta[:,::-1])
    if domain == "sliding_coulomb":
        v0 = rng.uniform(1.1, 1.5, n)
        a0 = rng.uniform(.15, .55, n)
        omega = np.zeros_like(beta)
    elif domain == "spring_mass":
        v0 = np.zeros(n)
        a0 = np.zeros(n)
        omega = rng.uniform(1.8, 3.0, (n, 2))
    else:
        raise ValueError(domain)
    return dict(domain=domain, f0=f0, x0=x0, v0=v0, a0=a0, beta=beta, omega=omega)

def physical_transition(c, offsets, dt):
    """Exact solution under constant force for dt. [context, hidden world, force]."""
    u = np.asarray(offsets, dtype=float)[None,None,:]
    beta = c["beta"][:,:,None]
    x0, v0, a0 = [c[k][:,None,None] for k in ("x0","v0","a0")]
    if c["domain"] == "sliding_coulomb":
        # m=1/beta, mu=(beta*F0-a0)/g; a=F/m-mu*g.
        a = a0 + beta*u
        x = x0 + v0*dt + .5*a*dt**2
        v = v0 + a*dt
        mu = (c["beta"]*c["f0"][:,None]-c["a0"][:,None])/G
        assert np.all(mu>=0) and np.all(v>0) and np.all(v0>0)
        assert np.allclose(a, beta*(c["f0"][:,None,None]+u)-mu[:,:,None]*G)
    else:
        # m=1/beta; k=m*omega^2; spring rest coordinate x_r=x0-F0/k.
        # m*x'' = F-k(x-x_r). Reset starts at rest at x0.
        w = c["omega"][:,:,None]
        x = x0 + beta*u/w**2*(1-np.cos(w*dt))
        v = beta*u/w*np.sin(w*dt)
    return np.broadcast_to(x, v.shape).copy(), v

def observe(c, offsets, dt, noise_v, noise_x, rng, standardized_noise=None):
    x, v = physical_transition(c, offsets, dt)
    # Common observation perturbations between paired hidden worlds, and between arms.
    # Different contexts and acquisition/evaluation are independent; evaluation is clean.
    n,_,p = v.shape
    if standardized_noise is None:
        standardized_noise = rng.normal(size=(2,n,1,p))
    return (x + noise_x*standardized_noise[0],
            v + noise_v*standardized_noise[1])

def features(c, offsets, dt, x, v):
    """Only observable state, action, endpoint. No hidden world labels/parameters."""
    # y is mean acceleration over observed interval, not instantaneous acceleration.
    return (v-c["v0"][:,None,None])/dt

def target(c, offsets, dt):
    x,v=physical_transition(c,offsets,dt)
    return features(c, offsets, dt, x, v)

def population_fit(y, offsets):
    # A shared regression on centered force and an intercept; training contexts only.
    u=np.asarray(offsets)
    X=np.tile(np.column_stack([np.ones(len(u)),u]),(y.shape[0]*y.shape[1],1))
    return np.linalg.lstsq(X,y.reshape(-1),rcond=None)[0]

def predict(method, prior_q, prior_s, us, ys, uq, lam, bandwidth):
    """Public observations only. Output shape [contexts, paired worlds, queries]."""
    n,w,_=ys.shape
    base=np.broadcast_to(prior_q[None,None,:],(n,w,len(uq))).copy()
    if method=="population" or len(us)==0:
        return base
    resid=ys-prior_s[None,None,:]
    if method=="mean_residual":
        return base+resid.mean(axis=-1,keepdims=True)
    if method in ("ridge_residual","local_ls"):
        # Adapt intercept and slope, use only identifiable subspace (pinv).
        # local_ls regularizes neither intercept nor slope; prior supplies nullspace.
        X=np.column_stack([np.ones(len(us)),us])
        L=lam if method=="ridge_residual" else 0.
        A=np.linalg.pinv(X.T@X+L*np.eye(2))@X.T
        coef=resid@A.T
        return base+coef@np.column_stack([np.ones(len(uq)),uq]).T
    if method=="memory_kernel":
        # Retrieve nonparametric transition residuals.
        weights=np.exp(-.5*((np.asarray(uq)[:,None]-us[None,:])/bandwidth)**2)
        weights/=weights.sum(axis=1,keepdims=True)
        return base+resid@weights.T
    raise ValueError(method)

def losses(pred, truth, uq, dt, goals):
    zero=int(np.flatnonzero(np.asarray(uq)==0)[0])
    nz=np.asarray(uq)!=0
    error=(pred[...,nz]-pred[...,zero,None])-(truth[...,nz]-truth[...,zero,None])
    # Goals are independent of true mechanism, units m/s of terminal velocity increment.
    # All candidates use identical action menu. Evaluate squared error of chosen outcome.
    costs=(truth[...,None,:]*dt-goals[None,None,:,None])**2
    idx=np.argmin((pred[...,None,:]*dt-goals[None,None,:,None])**2,axis=-1)
    realized=np.take_along_axis(costs,idx[...,None],axis=-1)[...,0]
    return {"effect_mse":np.mean(error**2,axis=-1),
            "response_mse":np.mean((pred-truth)**2,axis=-1),
            "center_mse":(pred[...,zero]-truth[...,zero])**2,
            "regret":np.maximum(0,realized-costs.min(axis=-1)).mean(axis=-1),
            "exact_candidate_rate":np.isclose(realized,costs.min(axis=-1),atol=1e-12,rtol=0).mean(axis=-1)}

def bootstrap(delta, rng, draws):
    """Stratified context bootstrap, preserving paired worlds already averaged."""
    a=np.asarray(delta)
    assert a.ndim==2  # domain, context
    sums=np.zeros(draws)
    for z in a:
        sums+=z[rng.integers(0,len(z),size=(draws,len(z)))].mean(axis=1)/len(a)
    return dict(mean=float(a.mean()), ci95=[float(t) for t in np.quantile(sums,[.025,.975])],
                n_contexts=int(a.size))

def evaluate(cfg, split, out):
    ds=cfg["domains"]; n=cfg["contexts"][split]
    uq=np.array(cfg["query_force_offsets_N"],float)
    us=np.array(cfg["support_force_offsets_N"],float)
    ur=np.zeros_like(us); dt=cfg["support_duration_s"]
    dts=(dt,cfg["transfer_duration_s"]); goals=np.linspace(-.4,.4,9)
    rows=[]; per={}; diagnostics=[]; examples=[]
    out.mkdir(parents=True,exist_ok=True)
    for di,domain in enumerate(ds):
        c=make_contexts(domain,n,cfg["seeds"][split]+100*di)
        train=make_contexts(domain,cfg["contexts"]["train"],cfg["seeds"]["train"]+100*di)
        priors={t:population_fit(target(train,uq,t),uq) for t in dts}
        s0=target(c,ur,dt)
        assert np.array_equal(s0[:,0],s0[:,1])
        # Check raw endpoints equality, not just an acceleration-derived representation.
        for field in physical_transition(c,ur,dt): assert np.array_equal(field[:,0],field[:,1])
        clean=target(c,us,dt)
        assert np.all(np.max(np.abs(clean[:,0]-clean[:,1]),axis=1)>0)
        noise_rng=np.random.default_rng(cfg["seeds"][split]+10000+di)
        z=noise_rng.normal(size=(2,n,1,len(us)))
        # Raw observables and evaluator-only labels archived for independent replay.
        # Learners below never read these files or receive hidden labels.
        public=dict(f0=c["f0"], x0=c["x0"], v0=c["v0"], support_offsets=us,
                    redundant_offsets=ur, query_offsets=uq, support_duration=dt,
                    transfer_duration=dts[1], goal_velocity_increments=goals)
        private=dict(beta=c["beta"], omega=c["omega"], a0=c["a0"], standardized_observation_noise=z)
        for t in dts:
            qx,qv=physical_transition(c,uq,t)
            private[f"query_x_{t}"]=qx;private[f"query_v_{t}"]=qv
        for nv in cfg["noise_velocity_sd_mps"]:
            nx=cfg["noise_position_sd_m"] if nv else 0.
            xr,vr=observe(c,ur,dt,nv,nx,noise_rng,z)
            xi,vi=observe(c,us,dt,nv,nx,noise_rng,z)
            public.update({f"x_redundant_{nv}":xr,f"v_redundant_{nv}":vr,
                           f"x_informative_{nv}":xi,f"v_informative_{nv}":vi})
            yr=features(c,ur,dt,xr,vr); yi=features(c,us,dt,xi,vi)
            # Swapping adjacent + / - force labels preserves response and action marginals.
            crossed=yi.reshape(n,2,-1,2)[...,::-1].reshape(yi.shape)
            assert np.array_equal(np.sort(yi,axis=-1),np.sort(crossed,axis=-1))
            assert np.array_equal(yr[:,0],yr[:,1])
            for t in dts:
                truth=target(c,uq,t)
                p=priors[t][0]+priors[t][1]*uq
                floor=np.mean((truth[:,0,uq!=0]-truth[:,1,uq!=0])**2,axis=-1)/4
                # Zero query is exactly preserved across worlds; hence response-difference floor.
                assert np.array_equal(truth[:,0,uq==0],truth[:,1,uq==0])
                diagnostics.append(dict(domain=domain,noise=nv,duration=t,
                    floor=float(floor.mean()),min_nonzero_query_gap=float(np.min(np.abs(truth[:,0,uq!=0]-truth[:,1,uq!=0]))),
                    support_n=len(us),sum_force_offsets=float(us.sum()),
                    total_abs_force_offset_N=float(np.abs(us).sum()), redundant_abs_force_offset_N=0.,
                    min_query_offset_gap_N=float(np.min(np.abs(uq[:,None]-us[None,:])))))
                for arm,ua,ya in [("none",us[:0],yi[...,:0]),("redundant",ur,yr),("informative",us,yi),("crossed",us,crossed)]:
                    ps=priors[dt][0]+priors[dt][1]*ua
                    for method in METHODS:
                        if method=="oracle":
                            if arm!="none": continue
                            pred=truth.copy()
                        else:
                            pred=predict(method,p,ps,ua,ya,uq,cfg["ridge_penalty"],cfg["memory_bandwidth_N"])
                        L=losses(pred,truth,uq,t,goals)
                        if arm=="redundant" and method!="oracle":
                            assert np.array_equal(pred[:,0],pred[:,1])
                            assert np.all(L["effect_mse"].mean(axis=1)+1e-10>=floor)
                        if method=="oracle":
                            assert np.max(L["effect_mse"])==0 and np.max(L["regret"])<1e-14
                        if not all(np.all(np.isfinite(x)) for x in L.values()): raise AssertionError("nonfinite")
                        key=(domain,nv,t,arm,method)
                        per[key]=L["effect_mse"].mean(axis=1)
                        for metric,arr in L.items():
                            rows.append(dict(domain=domain,noise_velocity_sd=nv,duration=t,arm=arm,method=method,metric=metric,mean=float(arr.mean()),context_sd=float(arr.mean(axis=1).std(ddof=1)),n_contexts=n))
                        if nv==.01 and t==dt and method=="ridge_residual":
                            examples.append(dict(domain=domain,arm=arm,pred=pred[0].tolist(),truth=truth[0].tolist()))
        np.savez_compressed(out/f"{split}_{domain}_observations.npz",**public)
        np.savez_compressed(out/f"{split}_{domain}_EVALUATOR_ONLY.npz",**private)
        # Save evaluator truth separately from observable data. No files are loaded by learners.
    rng=np.random.default_rng(cfg["seeds"]["bootstrap"])
    contrasts=[]
    for nv in cfg["noise_velocity_sd_mps"]:
        for t in dts:
            for m in METHODS[:-1]:
                for left,right in [("redundant","informative"),("crossed","informative"),("none","informative"),("none","crossed")]:
                    diff=np.stack([per[d,nv,t,left,m]-per[d,nv,t,right,m] for d in ds])
                    contrasts.append(dict(noise=nv,duration=t,method=m,contrast=f"{left} minus {right}",**bootstrap(diff,rng,cfg["bootstrap_draws"])))
    primary=next(a for a in contrasts if a["noise"]==.01 and a["duration"]==dt and a["method"]=="ridge_residual" and a["contrast"]=="redundant minus informative")
    # Preserve per-context primary and other contrasts for independently reanalysis.
    out.mkdir(parents=True,exist_ok=True)
    with (out/f"{split}_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/f"{split}_context_effects.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["domain","noise_velocity_sd","duration","arm","method","context_index","effect_mse"])
        for key,vals in per.items():
            w.writerows([(*key,i,float(v)) for i,v in enumerate(vals)])
    res=dict(split=split,primary=primary,contrasts=contrasts,diagnostics=diagnostics,example_pairs=examples,
        environment={"python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()},
        counts={"independent_contexts_per_domain":n,"hidden_worlds_per_context":2,"support_transitions_per_arm_per_world":len(us),"queries_per_duration_per_world":len(uq)})
    (out/f"{split}_results.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    return res

def main():
    p=argparse.ArgumentParser();p.add_argument("--config",type=Path,default=Path(__file__).with_name("protocol.json"));p.add_argument("--out",type=Path,default=Path("results"));p.add_argument("--split",choices=["dev","test"],default="test");a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    result=evaluate(cfg,a.split,a.out)
    print(json.dumps(result["primary"],indent=2))
if __name__=="__main__":
    main()
