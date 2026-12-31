"""Independent archive aggregation; simulator and scoring replay performed by run.py."""
import hashlib,json,pathlib
import numpy as np
from scipy.stats import t
P=pathlib.Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ci(x):
    x=np.asarray(x);m=x.mean();e=t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
    return [m,m-e,m+e]
def check(split):
    r=json.loads((P/split/'receipt.json').read_text());assert sha(P/'weights.npy')==r['weights_sha256'];rows=r['rows'];groups={}
    for row in rows:
        path=P/split/row['file'];assert sha(path)==row['sha256']
        with np.load(path) as a:
            assert a['obs'].shape==(101,6);assert a['actions'].shape==(100,2);assert a['scores'].shape==(45,169,3)
            assert np.isfinite(a['integration']).all() and np.isfinite(a['scores']).all()
            np.testing.assert_array_equal(a['scores'][:,:,2],.5*(a['scores'][:,:,0]+a['scores'][:,:,1]))
            j={'learned_endpoint':0,'learned_hold':1}.get(row['arm'],2)
            ix=np.argmin(a['scores'][:,:,j],axis=1);ix[-1]=np.argmin(a['scores'][-1,:,1]);np.testing.assert_array_equal(ix,a['choices'])
            np.testing.assert_array_equal(a['actions'][-8:],np.zeros([8,2]))
            d=np.linalg.norm(a['obs'][:,4:],axis=1);z=a['reward']
            check=dict(terminal=float(z[-1]==1),sustained=float(np.all(z[-8:]==1)),prehold=float(z[92]==1),ever=float(np.any(z[1:]==1)),terminal_mm=float(d[-1]*1000),prehold_mm=float(d[92]*1000),maxhold_mm=float(d[-8:].max()*1000),drift_mm=float(np.linalg.norm(a['obs'][-1,4:]-a['obs'][92,4:])*1000),query_count=45*169*12)
            for k,v in check.items():np.testing.assert_allclose(v,row[k],atol=1e-10,rtol=0)
            groups.setdefault((row['condition'],row['arm']),[]).append((row['seed'],check))
    num=0
    for cond,arms in r['results'].items():
        for arm,s in arms.items():
            if arm=='paired':
                for pair,metrics in s.items():
                    a,b=pair.split('-');ga=sorted(groups[cond,a]);gb=sorted(groups[cond,b]);assert [z[0] for z in ga]==[z[0] for z in gb]
                    for k,v in metrics.items():
                        np.testing.assert_allclose(ci([x[1][k]-y[1][k] for x,y in zip(ga,gb)]),v,atol=1e-10,rtol=0);num+=3
            else:
                g=groups[cond,arm]
                for k in g[0][1]:
                    np.testing.assert_allclose(np.mean([x[1][k] for x in g]),s[k],atol=1e-10,rtol=0);num+=1
    return {'records':len(rows),'record_metrics':len(rows)*9,'aggregate_fields':num,'receipt_sha256':sha(P/split/'receipt.json')}
tr=json.loads((P/'training_receipt.json').read_text());assert sha(P/'training.npz')==tr['data_sha256'];assert sha(P/'weights.npy')==tr['weights_sha256']
with np.load(P/'training.npz') as z:
    assert np.array_equal(np.unique(z['seed']),np.arange(53000,53096))
    assert len(z['seed'])==9600
    assert np.isfinite(z['x']).all() and np.isfinite(z['u']).all() and np.isfinite(z['y']).all()
out={'training_transitions':9600,'dev':check('dev'),'test':check('test'),'status':'PASS'}
(P/'independent_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
