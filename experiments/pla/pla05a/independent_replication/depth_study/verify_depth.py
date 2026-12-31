"""Replay executed native traces, recompute aggregate outcomes and independently validate compiled search."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
import argparse, hashlib, sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from physics import ACTIONS, features
from replicate import state_risk
from verify import verify
from run_depth import bank_beam, summarize, COHORTS, ARMS
def python_beam(s,w,gs,pause,H,mode):
    states=s[None,:];cost=np.zeros(1);first=None;ret=0;count=0
    for h in range(H):
        na=1 if pause[h] else 17
        a=np.tile(np.arange(na),len(states));ss=np.repeat(states,na,axis=0)
        ns=features(ss,ACTIONS[a])@w;ns[:,:2]+=ss[:,:2];count+=len(ns)
        risk=state_risk(ns)|state_risk((ss+ns)/2)
        cs=np.repeat(cost,na)+np.linalg.norm(ns[:,:2]-gs[h],axis=1)+.12*np.linalg.norm(ns[:,2:],axis=1)
        if mode==0:cs+=5*risk
        cs=np.nan_to_num(cs,nan=1e12,posinf=1e12,neginf=1e12)
        if mode==2:cs[risk]=np.inf
        fa=a if h==0 else np.repeat(first,na)
        ids=np.argsort(cs,kind='stable')[:6];ids=ids[np.isfinite(cs[ids])]
        if not len(ids):break
        states=ns[ids];cost=cs[ids];first=fa[ids];ret=int(first[0])
    return ret,count
def check_search():
    w=np.load(HERE.parent/'run/weights.npz')['bank']
    x=np.load(HERE.parent/'run/development.npz')['x']
    rng=np.random.default_rng(780193)
    cases=0
    for i in rng.choice(len(x),64,replace=False):
        s=x[i,1:5];g=rng.uniform(-.2,.2,(10,2));ps=np.zeros(10,bool);ps[6:]=True;wm=w[rng.integers(4)]
        for H in (1,10):
            for mode in (0,1):
                a,info=bank_beam(s,wm,g[:H],ps[:H],H,mode);b,n=python_beam(s,wm,g[:H],ps[:H],H,mode)
                assert a==b,(i,H,mode,a,b)
                assert info[0]==n
                cases+=1
    print('Compiled/planning-reference agreements:',cases,flush=True);return cases
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'run');p.add_argument('--workers',type=int,default=3);p.add_argument('--search-only',action='store_true');a=p.parse_args()
    cases=check_search()
    if a.search_only:return
    paths=sorted((a.out/'episodes').glob('*/*/*.npz'))
    posterior=(a.out/'posterior_results.json').exists()
    all_arms=ARMS+(['neural_posterior_tracker'] if posterior else [])
    expected=len(COHORTS)*12*len(all_arms)
    assert len(paths)==expected,(len(paths),expected)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:rows=list(ex.map(verify,paths,chunksize=2))
    d={'episodes':len(rows),'macros':sum(x['macros'] for x in rows),'microsteps':sum(x['microsteps'] for x in rows),'python_macro_checks':sum(x['python_macro_checks'] for x in rows),'search_reference_cases':cases,'exact_trajectory_and_metric_checks':True}
    old=json.loads((a.out/'results.json').read_text());new=summarize(a.out)
    assert old==new
    pairing_checks=0;cue_independent_checks=0
    for arm in all_arms:
        paths_id=sorted((a.out/'episodes'/'ID'/arm).glob('*.npz'))
        paths_shift=sorted((a.out/'episodes'/'cue_shift'/arm).glob('*.npz'))
        assert len(paths_id)==len(paths_shift)==12
        for a1,a2 in zip(paths_id,paths_shift):
            assert a1.name==a2.name
            with np.load(a1) as z1,np.load(a2) as z2:
                for k in ('initial','params','order','goals','length','pause','domain'):np.testing.assert_array_equal(z1[k],z2[k])
                pairing_checks+=1
                if arm.startswith('markov') or arm=='neural_posterior_tracker':
                    for k in ('actions','traces','stages'):np.testing.assert_array_equal(z1[k],z2[k])
                    cue_independent_checks+=1
    d['paired_identical_physics_ID_cue_shift']=pairing_checks
    d['cue_independent_exact_episode_matches']=cue_independent_checks
    if posterior:
        from posterior_cue import summarize as summarize_posterior
        previous=json.loads((a.out/'posterior_results.json').read_text())
        assert previous==summarize_posterior(a.out)
        d['posterior_results_sha256']=hashlib.sha256((a.out/'posterior_results.json').read_bytes()).hexdigest()
    for n in ('results.json','training_receipt.json','neural_weights.npz'):d[n+'_sha256']=hashlib.sha256((a.out/n).read_bytes()).hexdigest()
    (a.out/'verification.json').write_text(json.dumps(d,indent=2)+'\n')
    print(json.dumps(d,indent=2),flush=True)
if __name__=='__main__':main()
