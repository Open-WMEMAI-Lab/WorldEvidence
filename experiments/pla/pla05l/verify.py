"""Independent archived metric and paired-bootstrap verification."""
import json,pathlib,hashlib
import numpy as np
R=pathlib.Path(__file__).resolve().parent
rng=np.random.default_rng(2026122505)
def score(p,t):return (((p-t)**2).sum(-1)<((p-t[:,::-1])**2).sum(-1)).mean(1)
def verify(task):
    out=R/'results'/task;f=np.load(out/'test_predictions.npz');m=json.loads((out/'test.json').read_text())['metrics']
    t,c=f['target'],f['current'];n=len(t)
    assert hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest()==(out/'freeze.sha256').read_text()
    for k,row in m.items():
        p=f[k];a=score(p,t).mean();hw=(((p-t)**2).sum(-1)<((p[:,::-1]-t)**2).sum(-1)).mean()
        d=t[:,1]-t[:,0];dp=p[:,1]-p[:,0];nre=np.square(dp-d).sum()/np.square(d).sum()
        ratio=np.square(p-t).sum()/np.square(c-t).sum()
        for x,y in [('accuracy',a),('history_win',hw),('nre',nre),('endpoint_ratio',ratio)]:
            assert np.isclose(row[x],y,rtol=1e-12,atol=1e-12),(k,x,row[x],y)
        assert np.isclose(row['official']['normalized_response_error'],nre,atol=1e-12)
    B=rng.integers(n,size=(10000,n))
    report={}
    for l,r in [('paired_kernel__clean__correct','history_kernel__clean__correct'),('history_kernel__clean__correct','query_kernel__clean__correct'),('paired_kernel__clean__correct','query_kernel__clean__correct'),('paired_kernel__clean__correct','paired_kernel__clean__swapped'),('history_kernel__clean__correct','history_kernel__clean__swapped'),('paired_kernel__clean__correct','paired_kernel__dark_history__correct'),('history_kernel__clean__correct','history_kernel__dark_history__correct')]:
        dl=score(f[l],t)-score(f[r],t);v=dl[B].mean(1)
        report[l+' minus '+r]={'accuracy_difference_pp':float(100*dl.mean()),'paired_bootstrap_95ci_pp':(100*np.quantile(v,[.025,.975])).tolist()}
    return {'metrics_verified':len(m),'comparisons':report,'test_pairs':n}
res={}
for t in ['cube_gripper_carry','robot_arm_mass']:res[t]=verify(t)
(R/'results/verification.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
