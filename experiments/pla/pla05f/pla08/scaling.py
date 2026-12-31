"""Explore data-scaling sensitivity using existing physical branches, independent context splits and all ten subset orders."""
import numpy as np,json
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
R=Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
def get(seed,c):
    z=np.load(R/'branch'/f'{seed}_{c}.npz');b=z['branches']
    return z['features'],b[:,1,19,5]-b[:,0,19,5],b[:,1,-10:,5].mean(1)-b[:,0,-10:,5].mean(1)
def make(seeds,cs):
    d=[get(s,c) for s in seeds for c in cs];return tuple(np.concatenate([x[j] for x in d]) for j in range(3))
Xtest,short_test,long_test=make(P['branch_test_seeds'],['ood'])
seeds=P['training_seeds'];rows=[]
for r in range(10):
    order=np.random.default_rng(19420+r).permutation(seeds)
    for n in [4,8,16]:
        X,sh,lo=make(order[:n],P['training_conditions'])
        for key,y in [('early',sh),('delayed',lo)]:
            reg=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=4,max_features=.75,random_state=20261221,n_jobs=1).fit(X,y)
            pred=reg.predict(Xtest);choices=pred>0
            rows.append(dict(order_id=r,n_independent_training_seeds=n,selected_seeds=list(map(int,order[:n])),method=key,mean_delayed_utility=float((long_test*choices).mean()),delayed_mae=float(abs(pred-long_test).mean()),fraction_compensated=float(choices.mean()),predictions=pred.tolist()))
(R/'scaling.json').write_text(json.dumps(rows,indent=2))
for n in [4,8,16]:
 for m in ['early','delayed']:
    x=[v for v in rows if v['n_independent_training_seeds']==n and v['method']==m]
    print(n,m,'mean MAE',np.mean([j['delayed_mae'] for j in x]),'mean delayed utility',np.mean([j['mean_delayed_utility'] for j in x]),'range',min(j['mean_delayed_utility'] for j in x),max(j['mean_delayed_utility'] for j in x))
