"""Independently replay commanded episodes via the Python MuJoCo integration path."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,json,hashlib
import numpy as np
from physics import ACTIONS,make_model,start,switch,step,risk_trace,state
from pause_aware import context
from safety import P
ROOT=Path(__file__).resolve().parent
def replay(path):
    with np.load(path) as z:
        seed=int(path.stem);cohort=path.parent.parent.name;arm=path.parent.name
        params,dom,init,goals,schedule,offsets=context(seed,cohort)
        for key,val in [('params',params),('domain',dom),('initial',init),('goals',goals),('schedule',schedule),('offsets',offsets),('arm_name',arm)]:
            assert np.array_equal(z[key],val),(path,key)
        models=[make_model(p,dom) for p in params];m=models[schedule[0]];d=start(m,init)
        length=int(z['length']);pause=int(z['pause']);actions=z['actions'];tr=z['traces'];modes=z['physical_mode']
        assert len(actions)==8*length and tr.shape==(len(actions),30,7)
        assert np.all((actions>=0)&(actions<len(ACTIONS)))
        maxdiff=0.;n=0;stages=[]
        for j,g in enumerate(goals):
            risk=np.zeros(3,bool);pre=None
            for k in range(length):
                if j and k==offsets[j]:m=models[schedule[j]];d=switch(m,d)
                assert modes[n]==(schedule[j] if not j or k>=offsets[j] else schedule[j-1])
                if k>=length-pause:
                    assert actions[n]==0
                    if pre is None:pre=state(d).copy()
                trace=step(m,d,ACTIONS[actions[n]])
                diff=float(np.max(np.abs(trace-tr[n])));maxdiff=max(maxdiff,diff)
                assert diff<=1e-9,(path,n,diff)
                vr,_=risk_trace(trace);risk|=vr.astype(bool);n+=1
            s=state(d);er=np.linalg.norm(s[:2]-g);speed=np.linalg.norm(s[2:]);ok=er<=.055 and speed<=.14
            stages.append([er,speed,*risk,ok,ok and not risk.any(),np.linalg.norm(s[:2]-pre[:2])])
        assert np.allclose(stages,z['stages'],rtol=0,atol=1e-9),(path,'summary')
        expected=8*((length-pause)//2*4*289*(2+pause))
        assert int(z['pred_calls'])==expected,(path,'budget')
        return {'path':str(path.parent.parent.name+'/'+path.parent.name+'/'+path.name),'controls':len(actions),'microsteps':len(actions)*30,'prediction_calls':expected,'maximum_absolute_state_difference':maxdiff,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    paths=sorted((a.out/'episodes').glob('*/*/*.npz'));test_arms=json.loads((ROOT/'safety_confirmatory_arms.json').read_text())
    want={(c,m,s) for c in P['dev_cohorts'] for m in P['development_arms'] for s in P['dev_seeds']}|{(c,m,s) for c in P['test_cohorts'] for m in test_arms for s in P['test_seeds']}
    assert {(x.parent.parent.name,x.parent.name,int(x.stem)) for x in paths}==want,'incomplete cohort'
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,r in enumerate(ex.map(replay,paths),1):
            rows.append(r)
            if i%24==0:print(f'replayed {i}/{len(paths)}',flush=True)
    v={'episodes':len(rows),'native_controls':sum(x['controls'] for x in rows),'native_microsteps':sum(x['microsteps'] for x in rows),'max_abs_state_error':max(x['maximum_absolute_state_difference'] for x in rows),'records':rows}
    (a.out/'verification.json').write_text(json.dumps(v,indent=2)+'\n');print({k:v[k] for k in v if k!='records'})
if __name__=='__main__':main()
