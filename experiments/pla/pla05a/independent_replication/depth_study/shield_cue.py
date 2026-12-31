"""Evaluate a calibrated candidate filter with the frozen neural posterior controller."""
import argparse,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from run_depth import HERE,P,ACTIONS,context,SEQ,make_model,start,switch,state,macro,terminal_score,track_score,neural_raw,neural_transition,paired
from posterior_cue import fit_scale
COHORTS=['cue_shift','compound_ood'];ARMS=['posterior','shield']
def get_seeds(c):
    if c=='compound_ood':return list(range(93800,93812))
    old={ (tuple(context(s,'ID')[0]),tuple(context(s,'ID')[3])) for s in P['evaluation']['seeds']}
    seeds=[]
    for s in range(92800,93000):
        order,params,domain,init,goals=context(s,c);key=(tuple(order),tuple(init))
        if key not in old:seeds.append(s);old.add(key)
        if len(seeds)==12:break
    assert len(seeds)==12;return seeds
def calibrate(out,training):
    with np.load(training/'neural_weights.npz') as arr,np.load(HERE.parent/'run/development.npz') as z:
        vals=[]
        for m in range(4):
            ix=z['mode']==m;x=z['x'][ix];trace=z['trace'][ix]
            nextpred=neural_raw(np.c_[x,np.broadcast_to(np.eye(4)[m],(len(x),4))],arr)
            initial=x[:,1:5];predp=initial[:,:2]+nextpred[:,:2]
            vgap=np.maximum(0,np.linalg.norm(trace[:,:,4:6],axis=2).max(1)-np.maximum(np.linalg.norm(initial[:,2:],axis=1),np.linalg.norm(nextpred[:,2:],axis=1)))
            alpha=np.arange(1,31)[None,:,None]/30.;linear=initial[:,None,:2]+alpha*(predp-initial[:,:2])[:,None,:]
            pgap=np.linalg.norm(trace[:,:,1:3]-linear,axis=2).max(1)
            vals.append([float(np.quantile(vgap,.95,method='higher')),float(np.quantile(pgap,.95,method='higher'))])
    np.save(out/'allowances.npy',vals)
    (out/'calibration.json').write_text(json.dumps({'dev_rows':2400,'speed_and_position_allowances':vals,'fresh_seeds':{c:get_seeds(c) for c in COHORTS},'protocol_hash':hashlib.sha256((HERE/'SHIELD_PROTOCOL.json').read_bytes()).hexdigest()},indent=2)+'\n')
def choose(s,preds,prob,g,allow):
    weighted=np.einsum('i,iaj->aj',prob,preds)
    score=np.nan_to_num(track_score(s,weighted,g),nan=1e12,posinf=1e12)
    speed=np.maximum(np.linalg.norm(s[2:]),np.linalg.norm(preds[:,:,2:],axis=-1))+allow[:,None,0]
    rs=(speed-.75)/.75
    alpha=np.linspace(0,1,5)[None,None,:,None]
    pos=s[None,None,None,:2]+alpha*(preds[:,:,None,:2]-s[None,None,None,:2])
    margin=allow[:,None,None,1]
    dx=(np.abs(pos[...,0])+margin-.5)/.5;dy=(np.abs(pos[...,1])+margin-.29)/.29
    z=np.minimum((.042+margin-np.abs(pos[...,0]))/.042,(.065+margin-np.abs(pos[...,1]))/.065)
    risk=np.maximum(rs,np.maximum(dx.max(2),np.maximum(dy.max(2),z.max(2)))).max(0)
    safe=risk<=0
    if safe.any():return int(np.argmin(np.where(safe,score,np.inf))),False
    return int(np.lexsort((np.arange(17),score,risk))[0]),True
def episode(job):
    out,train,seed,c,arm=job;out=Path(out);train=Path(train);path=out/'episodes'/c/arm/f'{seed}.npz'
    if path.exists():return
    with np.load(train/'neural_weights.npz') as a:arr={k:a[k] for k in a.files}
    scale=np.load(train/'posterior_scales.npy');allow=np.load(out/'allowances.npy')
    order,params,domain,initial,goals=context(seed,c);models=[make_model(p,domain) for p in params];m=models[SEQ[0]];d=start(m,initial)
    length=44 if c=='compound_ood' else 28;pause=6 if c=='compound_ood' else 4
    stages=[];trace=[];actions=[];belief=[];planner=[];prob=np.ones(4)/4
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        violations=np.zeros(3,bool)
        for k in range(length):
            s=state(d)
            if k>=length-pause:
                a=0;plan=4;fallback=False
                if k==length-pause:prepause=s.copy()
                preds=np.stack([neural_transition(s[None,:],np.zeros(1,int),mode,arr)[0] for mode in range(4)])
            else:
                all_pred=np.stack([neural_transition(np.broadcast_to(s,(17,4)),np.arange(17),mode,arr) for mode in range(4)])
                if arm=='shield':a,fallback=choose(s,all_pred,prob,g,allow)
                else:
                    weighted=np.einsum('i,iaj->aj',prob,all_pred);a=int(np.argmin(np.nan_to_num(track_score(s,weighted,g),nan=1e12,posinf=1e12)));fallback=False
                preds=all_pred[:,a];plan=4*17
            tr,risk=macro(m,d,a,True);nxt=state(d);violations|=risk
            loglike=-.5*np.sum(((preds-nxt)/scale)**2,axis=1);mixed=.94*prob+.06/4;logp=np.log(mixed)+np.clip(loglike,-30,0);prob=np.exp(logp-logp.max());prob/=prob.sum()
            trace.append(tr);actions.append(a);belief.append(prob.copy());planner.append([plan,int(fallback),0])
        s=state(d);_,success=terminal_score(s,g);safe=success and not violations.any()
        stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violations,success,safe,np.linalg.norm(s[:2]-prepause[:2])])
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,initial=initial,params=params,order=order,goals=goals,stages=stages,actions=actions,traces=trace,belief=belief,planner=planner,domain=domain,length=length,pause=pause);tmp.replace(path)
def summarize(out):
    res={}
    for c in COHORTS:
        vals={}
        for a in ARMS:
            rows=[]
            for p in sorted((out/'episodes'/c/a).glob('*.npz')):
                with np.load(p) as z:
                    s=z['stages'];rows.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any(),s[:,1].mean(),s[:,8].mean(),z['planner'][:,1].sum()])
            vals[a]=np.array(rows);assert len(rows)==12
        res[c]={**{a:x.mean(0).tolist() for a,x in vals.items()},'shield_minus_posterior':paired(vals['shield'],vals['posterior'])}
    d={'metrics':['safe_stage','safe_episode','risk_any','mean_error_m','pause_drift_m','fallback_commands'],'results':res}
    (out/'results.json').write_text(json.dumps(d,indent=2)+'\n');return d
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'shield_run');p.add_argument('--training',type=Path,default=HERE/'run');p.add_argument('--workers',type=int,default=2);a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=True)
    t=time.time();calibrate(out,a.training)
    jobs=[(str(out),str(a.training),s,c,arm) for c in COHORTS for s in get_seeds(c) for arm in ARMS]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,_ in enumerate(ex.map(episode,jobs,chunksize=1),1):
            if i%12==0:print(f'{i}/48 shield episodes, {time.time()-t:.1f}s',flush=True)
    print(json.dumps(summarize(out),indent=2),flush=True)
if __name__=='__main__':main()
