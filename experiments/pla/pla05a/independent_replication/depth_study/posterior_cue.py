"""Frozen neural ensemble with evidence-conditioned cue distribution."""
import argparse, hashlib, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from run_depth import (HERE, COHORTS, P, ACTIONS, context, SEQ, make_model, start, switch, state, macro, terminal_score, track_score, neural_raw, neural_transition, paired)
def fit_scale(out):
    with np.load(out/'neural_weights.npz') as arr:
        with np.load(HERE.parent/'run/development.npz') as z:
            scales=[]
            for mode in range(4):
                ii=z['mode']==mode;x=z['x'][ii];y=z['y'][ii]
                pred=neural_raw(np.c_[x,np.broadcast_to(np.eye(4)[mode],(len(x),4))],arr)
                scales.append(np.maximum(np.sqrt(np.mean((pred-y)**2,axis=0)),[.005,.005,.05,.05]))
    np.save(out/'posterior_scales.npy',np.array(scales))
    (out/'posterior_calibration.json').write_text(json.dumps({'development_rows':2400,'scales':np.array(scales).tolist(),'protocol_sha256':hashlib.sha256((HERE/'POSTERIOR_PROTOCOL.json').read_bytes()).hexdigest()},indent=2)+'\n')
def episode(job):
    out,seed,c=job;out=Path(out);path=out/'episodes'/c/'neural_posterior_tracker'/f'{seed}.npz'
    if path.exists():return
    with np.load(out/'neural_weights.npz') as a:arr={k:a[k] for k in a.files}
    scale=np.load(out/'posterior_scales.npy')
    order,params,domain,initial,goals=context(seed,c)
    models=[make_model(p,domain) for p in params];m=models[SEQ[0]];d=start(m,initial)
    length=44 if c in ('tether_ood','compound_ood') else 28;pause=6 if c=='compound_ood' else 4
    stages=[];trace=[];actions=[];belief=[];planner=[];prob=np.ones(4)/4
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        violations=np.zeros(3,bool)
        for k in range(length):
            s=state(d)
            if k>=length-pause:
                a=0;plan=4
                if k==length-pause:prepause=s.copy()
                preds=np.stack([neural_transition(s[None,:],np.zeros(1,int),mode,arr)[0] for mode in range(4)])
            else:
                all_pred=np.stack([neural_transition(np.broadcast_to(s,(17,4)),np.arange(17),mode,arr) for mode in range(4)])
                weighted=np.einsum('i,iaj->aj',prob,all_pred)
                a=int(np.argmin(np.nan_to_num(track_score(s,weighted,g),nan=1e12,posinf=1e12)))
                preds=all_pred[:,a];plan=4*17
            tr,risk=macro(m,d,a,True);nxt=state(d);violations|=risk
            loglike=-.5*np.sum(((preds-nxt)/scale)**2,axis=1)
            mixed=.94*prob+.06/4;logp=np.log(mixed)+np.clip(loglike,-30,0);prob=np.exp(logp-logp.max());prob/=prob.sum()
            trace.append(tr);actions.append(a);belief.append(prob.copy());planner.append([plan,0,0])
        s=state(d);_,success=terminal_score(s,g);safe=success and not violations.any()
        stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violations,success,safe,np.linalg.norm(s[:2]-prepause[:2])])
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,initial=initial,params=params,order=order,goals=goals,stages=stages,actions=actions,traces=trace,belief=belief,planner=planner,domain=domain,length=length,pause=pause);tmp.replace(path)
def summarize(out):
    results={}
    def rows(c,a):
        paths=sorted((out/'episodes'/c/a).glob('*.npz'));outrows=[]
        for p in paths:
            with np.load(p) as z:
                s=z['stages'];outrows.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any(),s[:,1].mean(),s[:,8].mean(),z['planner'][:,0].sum()])
        return np.array(outrows)
    for c in COHORTS:
        post=rows(c,'neural_posterior_tracker');cue=rows(c,'neural_cue_tracker')
        result={'episodes':len(post),'posterior':post.mean(0).tolist()} if len(post) else {}
        if len(post)==len(cue)==12:result.update({'cue':cue.mean(0).tolist(),'posterior_minus_cue':paired(post,cue)})
        results[c]=result
    result={'metric_order':['safe_stage','safe_episode','risk_any','mean_error_m','pause_drift_m','planner_evals'],'cohorts':results}
    (out/'posterior_results.json').write_text(json.dumps(result,indent=2)+'\n');return result
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--out',type=Path,default=HERE/'run');pa.add_argument('--workers',type=int,default=1);pa.add_argument('--summary-only',action='store_true');a=pa.parse_args()
    out=a.out.resolve()
    if a.summary_only:print(json.dumps(summarize(out),indent=2));return
    t=time.time();fit_scale(out)
    jobs=[(str(out),seed,c) for c in COHORTS for seed in P['evaluation']['harder_seeds' if c=='compound_ood' else 'seeds']]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,_ in enumerate(ex.map(episode,jobs,chunksize=1),1):
            if i%12==0:print('Posterior episodes',i,'/',len(jobs),'seconds',time.time()-t,flush=True)
    print(json.dumps(summarize(out),indent=2))
if __name__=='__main__':main()
