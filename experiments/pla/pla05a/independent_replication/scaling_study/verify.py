import argparse, sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from replicate import SEQ,context,terminal_score
from physics import make_model,start,switch,state,step,ACTIONS,risk_trace
from native import macro
from experiment import list_jobs,results
def check(path):
    with np.load(path) as z:
        seed=int(path.stem);cohort=path.parent.parent.parent.name
        order,params,domain,init,goals=context(seed,cohort)
        for k,v in [('params',params),('order',order),('initial',init),('goals',goals)]:
            np.testing.assert_array_equal(z[k],v)
        assert str(z['domain'])==domain
        mlist=[make_model(q,domain) for q in params];m=mlist[SEQ[0]];d=start(m,init)
        length=int(z['length']);pause=int(z['pause']);actions=z['actions'];traces=z['traces'];stages=z['stages']
        assert len(actions)==len(traces)==8*length
        checks=0
        for j,g in enumerate(goals):
            if j and SEQ[j]!=SEQ[j-1]:m=mlist[SEQ[j]];d=switch(m,d)
            v=np.zeros(3,bool)
            for k in range(length):
                i=j*length+k;a=int(actions[i])
                if k>=length-pause:assert a==0
                if k==length-pause:pre=state(d).copy()
                if k in (0,length-1):
                    q=step(m,d,ACTIONS[a]);r=risk_trace(q)[0];checks+=1
                else:q,r=macro(m,d,a,True)
                np.testing.assert_array_equal(q,traces[i]);v|=np.asarray(r,dtype=bool)
            s=state(d);_,success=terminal_score(s,g)
            row=np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),v,success,success and not v.any(),np.linalg.norm(s[:2]-pre[:2])]
            np.testing.assert_array_equal(row,stages[j])
        return len(actions),checks
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'run');p.add_argument('--workers',type=int,default=2);a=p.parse_args();out=a.out.resolve()
    paths=sorted((out/'episodes').glob('*/*/*/*/*.npz'))
    expected=len(list_jobs(out,['scaling','guard']));assert len(paths)==expected,(len(paths),expected)
    with ProcessPoolExecutor(max_workers=a.workers) as e:rows=list(e.map(check,paths,chunksize=2))
    info={'episode_replays':len(rows),'macros':sum(r[0] for r in rows),'microsteps':30*sum(r[0] for r in rows),'python_macro_cross_checks':sum(r[1] for r in rows),'exact_trajectory_and_metric_replays':True}
    (out/'verification.json').write_text(json.dumps(info,indent=2)+'\n')
    results(out);print(json.dumps(info,indent=2),flush=True)
if __name__=='__main__':main()
