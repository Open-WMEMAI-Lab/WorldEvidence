"""Independently reconstruct every executed episode from native MuJoCo states."""
import argparse, json, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from physics import make_model, start, switch, state, step, ACTIONS, risk_trace
from native import macro
from replicate import P, SEQ, terminal_score, context, summarize
def verify(path):
    with np.load(path) as z:
        seed=int(path.stem);cohort=path.parent.parent.name
        order,params,domain,initial,goals=context(seed,cohort)
        np.testing.assert_array_equal(z['params'],params)
        np.testing.assert_array_equal(z['order'],order)
        np.testing.assert_array_equal(z['initial'],initial)
        np.testing.assert_array_equal(z['goals'],goals)
        assert str(z['domain'])==domain
        models=[make_model(p,domain) for p in params];m=models[SEQ[0]];d=start(m,initial)
        length=int(z['length']);pause=int(z['pause']);actions=z['actions'];traces=z['traces'];stages=z['stages']
        assert len(actions)==8*length and traces.shape==(8*length,30,7)
        python_checks=0
        for j,g in enumerate(goals):
            if j and SEQ[j]!=SEQ[j-1]:
                m=models[SEQ[j]];d=switch(m,d)
            violation=np.zeros(3,bool)
            for k in range(length):
                i=j*length+k;a=int(actions[i])
                if k>=length-pause: assert a==0
                if k==length-pause:prepause=state(d).copy()
                if k in (0,length-1):
                    tr=step(m,d,ACTIONS[a]);r=risk_trace(tr)[0]
                    python_checks+=1
                else:tr,r=macro(m,d,a,True)
                np.testing.assert_array_equal(tr,traces[i])
                violation|=r.astype(bool)
            s=state(d);cost,success=terminal_score(s,g)
            observed=np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),violation,success,success and not violation.any(),np.linalg.norm(s[:2]-prepause[:2])]
            np.testing.assert_array_equal(observed,stages[j])
        return {'file':str(path),'macros':len(actions),'microsteps':int(traces.shape[0]*30),'python_macro_checks':python_checks}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args();out=a.out.resolve()
    paths=sorted((out/'episodes').glob('*/*/*.npz'))
    expected=5*12*7
    assert len(paths)==expected,(len(paths),expected)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(verify,paths,chunksize=2))
    r={'episode_replays':len(rows),'macros':sum(r['macros'] for r in rows),'microsteps':sum(r['microsteps'] for r in rows),'python_macro_checks':sum(r['python_macro_checks'] for r in rows),'exact_trajectory_and_metric_checks':True}
    for n in ['train.npz','development.npz','weights.npz','results.json']:
        r[n+'_sha256']=hashlib.sha256((out/n).read_bytes()).hexdigest()
    (out/'verification.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(r,indent=2),flush=True)
if __name__=='__main__':main()
