"""Evaluate episode-level ranking, equal-budget selection and transfer from recorded outcomes."""
import numpy as np

TIMES=(3,6,9,12,15,18)
SCHEDULES={"early":(3,6,9,18),"late":(9,12,15,18),"uniform":(3,9,15,18),"goal_only":(18,)}
BUDGET=("early","late","uniform")


def twice_rank(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Invalid rank vector")
    return 2*(x[:,None]>x[None,:]).sum(1)+((x[:,None]==x[None,:]).sum(1)-1)


def midrank(x):
    return twice_rank(x)/(2*(len(x)-1))


def result(cost,truth,action_only):
    x=np.asarray(cost,dtype=np.float64);t=np.asarray(truth,dtype=np.float64);a=np.asarray(action_only,dtype=np.float64)
    if x.shape!=(8,len(TIMES)) or t.shape!=(8,) or a.shape!=(8,) or not all(np.isfinite(v).all() and (v>=0).all() for v in (x,t,a)):
        raise ValueError("Incomplete matched native menu")
    # Rank regret is zero for the best tied truth candidate(s); 1 for a unique worst.
    rank=midrank(t);rank-=rank.min()
    def score(selected):
        selected=np.asarray(selected,dtype=np.int64)
        if selected.size==0:raise ValueError("Empty candidate selection")
        return dict(indices=selected.tolist(),rank_regret=float(rank[selected].mean()),
                    path_regret=float((t[selected]-t.min()).mean()))
    def select(v):return score(np.flatnonzero(v==v.min()))
    # Integer doubled ranks avoid false unequal ties from float roundoff.
    r=np.stack([twice_rank(x[:,i]) for i in range(x.shape[1])],axis=1)
    out={k:select(r[:,[TIMES.index(i) for i in steps]].sum(1)) for k,steps in SCHEDULES.items()}
    out["random"]=score(np.arange(8))
    out["minimum_motion"]=select(a)
    return out


def choose(rows):
    if not rows:raise ValueError("No source calibration")
    means={a:float(np.mean([r[a]["rank_regret"] for r in rows])) for a in BUDGET}
    if not all(0<=v<=1 for v in means.values()):raise ValueError("Invalid source rank regret")
    # Fixed public schedule order resolves source ties, never test outcomes.
    return min(BUDGET,key=means.get),means


def transfer(source,target):
    if not target:raise ValueError("No held-out target")
    chosen,source_means=choose(source)
    test={a:float(np.mean([r[a]["rank_regret"] for r in target])) for a in BUDGET}
    if not all(0<=v<=1 for v in test.values()):raise ValueError("Invalid test rank regret")
    oracle=min(BUDGET,key=test.get)
    return dict(selected=chosen,source_means=source_means,target_means=test,
                target_hindsight_best=oracle,extra_regret=test[chosen]-test[oracle],
                versus_uniform=test[chosen]-test["uniform"],
                paired_vs_uniform=[r[chosen]["rank_regret"]-r["uniform"]["rank_regret"] for r in target])


def truth(candidates,reference,domain,donor_native=None,ref_native=None):
    candidates=np.asarray(candidates,dtype=np.float64);reference=np.asarray(reference,dtype=np.float64)
    if domain not in ("droid","bridge","rt1","soarm","ur5") or candidates.shape!=(8,18,7) or reference.shape!=(18,7) or not np.isfinite(candidates).all() or not np.isfinite(reference).all():
        raise ValueError("Wrong common six-second motion menu")
    if domain=="soarm":
        # Native joint state, not nominal FK, is ground truth. Scale from donor
        # motion only; no test information is used to choose active dimensions.
        u=np.asarray(donor_native,dtype=np.float64);v=np.asarray(ref_native,dtype=np.float64)
        if u.shape!=(8,19,6) or v.shape!=(19,6) or not np.isfinite(u).all() or not np.isfinite(v).all():raise ValueError("Missing SO native measurements")
        scale=np.quantile(u.reshape(-1,6),.75,axis=0)-np.quantile(u.reshape(-1,6),.25,axis=0)
        active=scale>1e-8
        if not active.any():raise ValueError("No varying donor native coordinate")
        displacement=(u[:,1:]-u[:,:1])[:,:,active]/scale[active]
        target=(v[1:]-v[:1])[:,active]/scale[active]
    else:
        displacement=candidates[:,:,:3].cumsum(1);target=reference[:,:3].cumsum(0)
    if not np.isfinite(displacement).all() or not np.isfinite(target).all():raise ValueError("Invalid physical displacement")
    return np.linalg.norm(displacement-target,axis=-1).mean(1),np.linalg.norm(displacement,axis=-1).mean(1)
