"""Paired regret, cross-protocol agreement, and held-out calibrated abstention."""
import argparse,json,pathlib
import numpy as np
R=pathlib.Path(__file__).resolve().parent
TOL=.5 # mm
def costs(source,zero,last,goals):
    # input: context x action x horizon x coordinate; goals context x goal x coordinate
    return np.stack([np.linalg.norm(y[:,:, :,None,:]-goals[:,None,None,:,:],axis=-1)*1000
                     for y in [source,zero,last]],axis=0) # protocol, ctx, action, horizon, goal
def scorers(cost,positions):
    src,z,l=cost; avg=(z+l)/2
    # worst pairwise cost-gap residual is range of per-action residual
    pair=np.ptp(avg-src,axis=1).max(axis=-1)
    # Minkowski + triangle bound per action, based only on calibration endpoints:
    # absolute endpoint bound for mean costs, not norm of midpoint position; use mean of per-protocol norms instead.
    abs_bound=(np.linalg.norm(positions[1]-positions[0],axis=-1)+np.linalg.norm(positions[2]-positions[0],axis=-1)).max(axis=1)*1000
    # factor 2 for pairwise difference of mean cost errors is absorbed by sum above
    return pair,abs_bound
def thresh(x,level=.95):
    k=int(np.ceil((len(x)+1)*level))
    return np.sort(x,axis=0)[k-1] if k<=len(x) else np.full(x.shape[1:],np.inf)
def evaluate(cost,pair_t,abs_t):
    src,z,l=cost;avg=(z+l)/2
    best=src.min(axis=1)
    zi=z.argmin(axis=1);li=l.argmin(axis=1);ai=avg.argmin(axis=1)
    sort=np.sort(avg,axis=1);margin=sort[:,1]-sort[:,0]
    agree=zi==li
    def reg(a): return np.take_along_axis(src,a[:,None],axis=1)[:,0]-best
    r=reg(ai); rz=reg(zi);rl=reg(li)
    choices={'zero':(np.ones_like(agree),rz),'last_control':(np.ones_like(agree),rl),'mean':(np.ones_like(agree),r),'consensus':(agree,rz),'pair_calibration':(margin>pair_t[None,:,None],r),'endpoint_calibration':(margin>abs_t[None,:,None],r)}
    return choices,margin,agree,r,rz,rl
def summarize(choices,seed=2344):
    result={}
    for name,(sel,reg) in choices.items():
        n=sel.shape[0];gen=np.random.default_rng(seed);idx=gen.integers(0,n,(2000,n))
        row=[]
        for h in range(sel.shape[1]):
            c=sel[:,h,:].sum(1);wrong=(sel[:,h,:]&(reg[:,h,:]>TOL)).sum(1);rr=(sel[:,h,:]*reg[:,h,:]).sum(1)
            total=int(c.sum());cov=total/sel[:,h,:].size
            boot_cov=c[idx].sum(1)/(n*sel.shape[-1]); denom=c[idx].sum(1)
            br=np.divide(wrong[idx].sum(1),denom,out=np.full(len(idx),np.nan),where=denom!=0)
            row.append({'queries':int(sel[:,h,:].size),'selected':total,'coverage':float(cov),'coverage_ci':np.quantile(boot_cov,[.025,.975]).tolist(),'wrong':int(wrong.sum()),'risk':float(wrong.sum()/total) if total else None,'risk_ci':np.nanquantile(br,[.025,.975]).tolist() if np.isfinite(br).any() else None,'mean_regret_mm':float(rr.sum()/total) if total else None})
        result[name]=row
    return result
def main():
    p=np.load(R/'results/native_rollouts.npz',allow_pickle=False);h=p['horizons']
    cs={};pos={}
    for s in ('calibration','test'):
        q=p[s+'_qpos'];pos[s]=q[:,:3,:,h,:][:,:,:,:,2:4].transpose(1,0,2,3,4)
        goals=q[:,0,0,0,2:4,None].transpose(0,2,1)+p['offsets'][None]
        cs[s]=costs(*pos[s],goals)
    pair,ab=scorers(cs['calibration'],pos['calibration'])
    tpair,tabs=thresh(pair),thresh(ab)
    choices,margin,agree,r,rz,rl=evaluate(cs['test'],tpair,tabs)
    summary={'horizons_steps':h.tolist(),'n_calibration':len(pair),'n_test':len(agree),'pair_threshold_mm':tpair.tolist(),'endpoint_threshold_mm':tabs.tolist(),'tolerance_mm':TOL,'native':summarize(choices),'exact_restore':bool(np.array_equal(p['test_qpos'][:,0],p['test_qpos'][:,3]))}
    np.savez_compressed(R/'results/native_decisions.npz',costs=cs['test'],margin=margin,agree=agree,mean_regret=r,zero_regret=rz,last_regret=rl,**{name+'_selected':sel for name,(sel,_) in choices.items()})
    # Use goals fixed before evaluating held-out outcomes.
    args=argparse.ArgumentParser();args.add_argument('--archive',type=pathlib.Path,required=True);a=args.parse_args()
    d=np.load(a.archive,allow_pickle=False); groups=np.unique(d['context']);idx=np.stack([np.where(d['context']==g)[0] for g in groups]);assert idx.shape==(30,3)
    tasks=d['task'][idx[:,0]]; ah=np.array([16,32,64,128]);qq=np.stack([d[k][idx][:,:,ah,:3] for k in ('q','raw','refresh')])
    off=np.array([[x,y,z] for x in [-.025,0,.025] for y in [-.025,0,.025] for z in [0,.025]])
    goals=d['q'][idx[:,0],0,:3,None].transpose(0,2,1)+off[None]
    cost=costs(*qq,goals);pa,ab=scorers(cost,qq)
    # Leave-one-task-out grouped calibration, max residual across the 9 other tasks.
    # Empirical risk/coverage only; no distributional assumption asserted.
    merged={}
    for task in np.unique(tasks):
        test=tasks==task;train=~test
        pt=np.max(pa[train],axis=0);at=np.max(ab[train],axis=0)
        ch,*_=evaluate(cost[:,test],pt,at)
        for k,(s,r) in ch.items():
            if k not in merged:merged[k]=(np.zeros((30,len(ah),len(off)),bool),np.zeros((30,len(ah),len(off))))
            merged[k][0][test]=s;merged[k][1][test]=r
    # archive cluster bootstrap at task (3 parents nested), not query.
    clustered={k:(np.stack([s[tasks==t] for t in np.unique(tasks)]).transpose(0,2,1,3).reshape(10,len(ah),-1),np.stack([r[tasks==t] for t in np.unique(tasks)]).transpose(0,2,1,3).reshape(10,len(ah),-1)) for k,(s,r) in merged.items()}
    summary['archived']={'horizons':ah.tolist(),'contexts':30,'tasks':10,'queries_per_context_horizon':len(off),'source':'archived CF64k recorded end-effector trajectories, not independent source verification except 2 original NPZ','analysis':summarize(clustered)}
    (R/'results/summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
