"""Exact native replay, independent estimator checks, and paired reset/metric audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent;PARENT=HERE.parents[1];sys.path.insert(0,str(PARENT))
from verify import verify
from run_extra import COHORTS,ARMS,SEQ,context,make_model,start,state,features,outputs,ACTIONS,transition,track_score,summary
def audit(path):
    row=verify(path)
    cohort=path.parent.parent.name;arm=path.parent.name
    with np.load(PARENT/'run/weights.npz') as q:
        w=q['bank'];pool=q['pooled'].copy();scale=q['scale']
    prob=np.ones(4)/4;cum=np.zeros(4);history=[];cov=.2*np.eye(pool.shape[0])
    seed=int(path.stem);order,params,domain,init,goals=context(seed,cohort)
    m=make_model(params[SEQ[0]],domain);s=state(start(m,init));n_updates=0;decision_checks=0
    with np.load(path) as z:
        L=int(z['length']);pause=int(z['pause']);acts=z['actions'];traces=z['traces']
        for i,a in enumerate(acts):
            j=i//L;k=i%L
            if k>=L-pause:actual=0
            else:
                model=pool if arm=='pooled_rls' else w[int(order[SEQ[j]])] if arm=='privileged_ridge' else np.einsum('k,kdo->do',prob,w)
                pred=transition(np.broadcast_to(s,(17,4)),np.arange(17),model)
                actual=int(np.argmin(np.nan_to_num(track_score(s,pred,goals[j]),nan=1e12,posinf=1e12)))
            assert actual==a,(path,i,actual,a);decision_checks+=1
            n=np.r_[traces[i,-1,1:3],traces[i,-1,4:6]]
            x=features(s,ACTIONS[a]);y=outputs(s,n);dn=0.
            if arm=='pooled_rls':
                cx=cov@x;gain=cx/(.995+x@cx);delta=np.outer(gain,y-x@pool)
                pool=pool+delta;cov=(cov-np.outer(gain,x@cov))/.995;dn=float(np.linalg.norm(delta));n_updates+=1
            if arm in ('stationary','recent4'):
                ll=np.clip(-.5*np.sum(((np.einsum('d,kdo->ko',x,w)-y)/scale)**2,axis=1),-30,0)
                if arm=='stationary':cum=cum+ll;v=cum
                else:
                    history.append(ll);v=np.sum(history[-4:],axis=0)
                u=np.exp(v-v.max());prob=u/u.sum()
            np.testing.assert_array_equal(z['belief'][i],prob)
            np.testing.assert_equal(z['updates'][i],dn)
            s=n
        np.testing.assert_array_equal(z['final_pool'],pool)
        assert int(z['update_count'])==n_updates
    row['decision_checks']=decision_checks;row['rls_updates']=n_updates
    return row
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'run');p.add_argument('--workers',type=int,default=6);a=p.parse_args();out=a.out.resolve()
    paths=sorted((out/'episodes').glob('*/*/*.npz'));assert len(paths)==240
    with ProcessPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(audit,paths,chunksize=2))
    compare=0;cue_checks=0
    for c in COHORTS:
        for arm in ARMS:
            for path in sorted((out/'episodes'/c/arm).glob('*.npz')):
                base=PARENT/'run/episodes'/c/'pooled_tracker'/path.name
                with np.load(path) as a1,np.load(base) as a2:
                    for k in ('initial','params','order','goals','length','pause','domain'):np.testing.assert_array_equal(a1[k],a2[k])
                compare+=1
    for arm in ARMS:
        for path in sorted((out/'episodes'/'ID'/arm).glob('*.npz')):
            with np.load(path) as a1,np.load(out/'episodes'/'cue_shift'/arm/path.name) as a2:
                for k in ('initial','params','order','goals','actions','traces','stages','updates','belief'):np.testing.assert_array_equal(a1[k],a2[k])
            cue_checks+=1
    old=json.loads((out/'results.json').read_text());assert old==summary(out)
    res={'episodes':len(rows),'macros':sum(x['macros'] for x in rows),'microsteps':sum(x['microsteps'] for x in rows),'python_macro_checks':sum(x['python_macro_checks'] for x in rows),'decision_checks':sum(x['decision_checks'] for x in rows),'pooled_RLS_actual_updates':sum(x['rls_updates'] for x in rows),'matched_parent_reset_checks':compare,'cue_independent_exact_episode_matches':cue_checks,'exact_trajectory_and_metric_checks':True,'results_sha256':hashlib.sha256((out/'results.json').read_bytes()).hexdigest()}
    (out/'verification.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':main()
