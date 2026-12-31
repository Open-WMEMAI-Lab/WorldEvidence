"""Independently verify selected native counterfactuals, fixed sampled alternatives and all scores."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,copy,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from physics import make_model,start,switch,state,step,risk_trace,ACTIONS
from replicate import History
from pause_aware import context,PAIRS
from branch_diagnostic import P,ROOT,observed_both_scores
def run(job):
    seed,out=job;out=Path(out)
    with np.load(out/'episodes/compound/endpoint'/f'{seed}.npz') as e:commands=e['actions'];tr=e['traces']
    with np.load(out/'branches'/f'{seed}.npz') as r:sel=r['selected'];tc=r['true_cost'];rr=r['true_risk'];scores=r['predicted_scores'];tails=r['predicted_tail_only_probability'];obs=r['observations'];inds=r['query_indices']
    w=np.load(ROOT/'weights.npz');h=History(w['bank'],w['pooled'],w['scale']);params,dom,init,goals,schedule,offsets=context(seed,'compound')
    ms=[make_model(p,dom) for p in params];m=ms[schedule[0]];d=start(m,init);n=0;i=0;checked=0
    for j,g in enumerate(goals):
        for k in range(44):
            if j and k==offsets[j]:m=ms[schedule[j]];d=switch(m,d)
            s=state(d)
            if j in P['stages'] and k==P['control']:
                assert np.array_equal(s,obs[i]) and np.array_equal(inds[i],[j,k]);ss,ix,tail=observed_both_scores(s,h,g)
                assert np.array_equal(ix,sel[i]) and np.allclose(ss,scores[i],rtol=0,atol=1e-10) and np.allclose(tail,tails[i],rtol=0,atol=1e-10)
                for a in sorted(set([*ix,0,288])):
                    q=copy.copy(d);p1,p2=PAIRS[a];risk=[]
                    for u in (p1,p2,0,0,0,0,0,0):
                        x=step(m,q,ACTIONS[u]);r,_=risk_trace(x);risk.append(bool(r.any()))
                        if len(risk)==2:c1=float(np.linalg.norm(state(q)[:2]-g)+.12*np.linalg.norm(state(q)[2:]))
                    c2=float(np.linalg.norm(state(q)[:2]-g)+.12*np.linalg.norm(state(q)[2:]));r1=any(risk[:2]);r2=any(risk[2:])
                    arow=[c1,c2,.5*c1+.5*c2+5*r1,.5*c1+.5*c2+2.5*r1+2.5*(r1 or r2)]
                    assert np.array_equal([r1,r2],rr[i,a]) and np.allclose(arow,tc[i,a],atol=1e-9,rtol=0),(seed,j,k,a)
                    checked+=1
                i+=1
            a=commands[n];z=step(m,d,ACTIONS[a]);assert np.array_equal(z,tr[n]),(seed,j,k);h.update(s,int(a),state(d),True);n+=1
    return checked
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);q=p.parse_args()
    with ProcessPoolExecutor(max_workers=q.workers) as ex:counts=list(ex.map(run,[(s,q.out) for s in P['seeds']]))
    v={'source_contexts':len(counts),'queries':len(counts)*len(P['stages']),'all_predicted_score_arrays_verified':True,'selected_and_fixed_alternative_native_branches_replayed':sum(counts),'scope':'Selected candidate of each method and menu indices 0 and 288 at every query; 160 full candidate actual menus executed by original native runner. Common-state reference trajectory independently replayed.'}
    (q.out/'branch_verification.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
if __name__=='__main__':main()
