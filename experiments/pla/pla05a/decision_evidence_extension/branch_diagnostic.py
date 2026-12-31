"""Common-state native counterfactual branch audit of phase-specific risk scoring."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,copy,json,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
from physics import make_model,start,switch,state,features,outputs,risk_trace,step,ACTIONS
from native import macro
from replicate import History
from pause_aware import context,PAIRS
from compound import score_paths
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'branch_protocol.json').read_text())
def observed_both_scores(s,h,g):
    e,f,er,hr=score_paths(s,h.weights,g,6)
    p=h.prob
    joint=p@(.5*(e+5*er)+.5*(f+5*hr));phase=p@(.5*e+.5*f+5*er);imm=p@(e+5*er)
    assert np.allclose(joint-phase,2.5*(p@(hr.astype(float)-er.astype(float))),rtol=0,atol=1e-9)
    j=int(np.lexsort((np.arange(289),imm,joint))[0]);k=int(np.lexsort((np.arange(289),imm,phase))[0])
    return np.stack([joint,phase]),np.array([j,k]),p@(hr.astype(float)-er.astype(float))
def true_menu(m,d,g):
    loss=np.empty((289,4));micro=np.zeros((289,2),bool)
    # Copy exact current simulator state. Counterfactual branches freeze the plant during
    # Evaluate two active macros and six hypothetical zero-control macros.
    for i,(a,b) in enumerate(PAIRS):
        q=copy.copy(d);_,r1=macro(m,q,int(a));_,r2=macro(m,q,int(b));r12=bool((r1|r2).any())
        sp=state(q);c1=float(np.linalg.norm(sp[:2]-g)+.12*np.linalg.norm(sp[2:]))
        rt=False
        for _ in range(6):
            _,r=macro(m,q,0);rt|=bool(r.any())
        sf=state(q);c2=float(np.linalg.norm(sf[:2]-g)+.12*np.linalg.norm(sf[2:]))
        micro[i]=(r12,rt)
        loss[i]=(c1,c2,.5*c1+.5*c2+5*r12,.5*c1+.5*c2+2.5*r12+2.5*(r12 or rt))
    return loss,micro
def run(job):
    seed,out=job;out=Path(out);path=out/'branches'/f'{seed}.npz'
    if path.exists():return seed
    f=out/'episodes/compound/endpoint'/f'{seed}.npz'
    with np.load(f) as episode:
        recorded=episode['traces'];commands=episode['actions']
    w=np.load(ROOT/'weights.npz');h=History(w['bank'],w['pooled'],w['scale'])
    params,dom,init,goals,schedule,offsets=context(seed,'compound')
    models=[make_model(p,dom) for p in params];m=models[schedule[0]];d=start(m,init)
    true_cost=[];true_risk=[];pred=[];selected=[];tail=[];obs=[];indices=[]
    n=0
    for j,g in enumerate(goals):
        for k in range(44):
            if j and k==offsets[j]:m=models[schedule[j]];d=switch(m,d)
            s=state(d)
            if j in P['stages'] and k==P['control']:
                scores,which,tails=observed_both_scores(s,h,g)
                tc,tr=true_menu(m,d,g)
                true_cost.append(tc);true_risk.append(tr);pred.append(scores);selected.append(which);tail.append(tails);obs.append(s);indices.append([j,k])
            a=int(commands[n]);tr,_=macro(m,d,a,True)
            assert np.array_equal(tr,recorded[n]),(seed,j,k)
            h.update(s,a,state(d),True);n+=1
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,true_cost=true_cost,true_risk=true_risk,predicted_scores=pred,selected=selected,predicted_tail_only_probability=tail,observations=obs,query_indices=indices)
    return seed
def summarize(out):
    all_rows=[];counts={'queries':0,'different_choices':0,'phase_lower_tail_free_regret':0,'phase_higher_tail_free_regret':0}
    for s in P['seeds']:
        with np.load(out/'branches'/f'{s}.npz') as z:
            c=z['true_cost'];r=z['true_risk'];i=z['selected'];q=np.arange(len(i));a=c[q,i[:,0]];b=c[q,i[:,1]]
            mm=c[:,:,2].min(1);ra=a[:,2]-mm;rb=b[:,2]-mm;dr=rb-ra
            counts['queries']+=len(i);counts['different_choices']+=int((i[:,0]!=i[:,1]).sum());counts['phase_lower_tail_free_regret']+=int((dr<-1e-12).sum());counts['phase_higher_tail_free_regret']+=int((dr>1e-12).sum())
            # context means: same recorded state for both arms.
            all_rows.append(np.stack([a[:,0],b[:,0],a[:,1],b[:,1],ra,rb,r[q,i[:,0],0],r[q,i[:,1],0],r[q,i[:,0],1],r[q,i[:,1],1]],axis=1).mean(0))
    X=np.stack(all_rows);d=X[:,1::2]-X[:,::2];mu=d.mean(0);half=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d));stats={'counts':counts,'context_count':len(X),'metrics':['active_loss','hypothetical_hold_loss','native_phase_cost_regret','active_risk','hypothetical_hold_risk'],'joint_mean':X[:,::2].mean(0).tolist(),'phase_mean':X[:,1::2].mean(0).tolist(),'paired_difference':mu.tolist(),'ci95_low':(mu-half).tolist(),'ci95_high':(mu+half).tolist()}
    (out/'branch_summary.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats)
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--workers',type=int,default=6);q=a.parse_args();out=q.out.resolve()
    with ProcessPoolExecutor(max_workers=q.workers) as ex:
        for i,s in enumerate(ex.map(run,[(s,out) for s in P['seeds']]),1):
            if i%4==0:print(f'{i}/{len(P["seeds"])} native common-state diagnostic',flush=True)
    summarize(out)
if __name__=='__main__':main()
