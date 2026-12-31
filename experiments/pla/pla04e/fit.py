"""Fit CPU learners under matched acquisition budgets using training and development data."""
import json,hashlib,time
import numpy as np,joblib
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import ExtraTreesRegressor
from generate import ROOT,load,inputs,target
R=ROOT/'models'
R.mkdir(exist_ok=True)
ALLOC=['biased','balanced','paired']
def allocation(i,design):
    # Deterministic permuted block positions; never depends on simulator outcomes.
    rank=np.empty(128,int);rank[np.random.default_rng(46198).permutation(128)]=np.arange(128)
    r=rank[i]
    if design=='paired':return [(0,int(r>=64)),(1,int(r>=64))]
    first=r<(116 if design=='biased' else 64)
    return [(0,0),(1,1)] if first else [(0,1),(1,0)]
def select(ds,design):
    xs=[];ys=[];rec=[];pair_u=[];pair_y=[];works=[]
    for i,d in enumerate(ds):
        X=inputs(d);Y=target(d)
        chosen=allocation(i,design)
        rec.append({'seed':int(d['seed']),'strata':chosen})
        for w,o in chosen:
            xs.append(X[w,o]);ys.append(Y[w,o]);works.append(float(Y[w,o,:,3].sum()))
        if design=='paired':
            o=chosen[0][1];assert chosen[1][1]==o
            assert np.array_equal(d['prior'][0],d['prior'][1])
            lo,hi=d['params'][2:4];slope=(Y[1,o]-Y[0,o])/(hi-lo)
            v=Y[0,o]+(.06-lo)*slope
            # predictor sees observed evidence, offset and target only, no regime label
            u=np.delete(X[0,o],5,axis=-1)
            pair_u.append(u);pair_y.append(np.concatenate([v,.02*slope],axis=-1))
    return np.concatenate(xs),np.concatenate(ys),rec,(np.concatenate(pair_u),np.concatenate(pair_y)) if pair_u else None,works
def reg(model):
    return TransformedTargetRegressor(regressor=model,transformer=StandardScaler())
def ridge():
    return reg(make_pipeline(StandardScaler(),PolynomialFeatures(degree=3,include_bias=False),StandardScaler(),Ridge(alpha=1.)))
def mlp(seed):
    return reg(make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,64),activation='relu',solver='adam',max_iter=100,batch_size=256,random_state=seed,tol=0,n_iter_no_change=1000,early_stopping=False)))
def mask(X):
    X=X.copy();X[:,5]=0.06;return X
def predict(name,m,X):
    if name.endswith('_masked') or '_masked_' in name:X=mask(X)
    if name=='paired_slope':
        u=np.delete(X,5,axis=1);z=m.predict(u);return z[:,:5]+(X[:,5:6]-.06)/.02*z[:,5:]
    return m.predict(X)
def fit():
    train=list(load('train'));dev=list(load('dev'));assert len(train)==128 and len(dev)==24
    allrec={};design_receipts={};dx=np.concatenate([inputs(d).reshape(-1,8) for d in dev]);dy=np.concatenate([target(d).reshape(-1,5) for d in dev])
    for design in ALLOC:
        X,Y,sel,pair,work=select(train,design)
        assert len(X)==10496
        counts=np.zeros((2,2),int)
        for r in sel:
            for w,o in r['strata']:counts[w,o]+=1
        design_receipts[design]={'selection':sel,'rows':len(X),'calibration_count':256,'stratum_counts':counts.tolist(),'actual_query_work_J':float(sum(work)),'X_sha256':hashlib.sha256(X.tobytes()).hexdigest(),'Y_sha256':hashlib.sha256(Y.tobytes()).hexdigest()}
        arms=[(design+'_ridge',ridge(),X,Y),(design+'_trees',ExtraTreesRegressor(n_estimators=100,min_samples_leaf=3,random_state=21,n_jobs=6),X,Y)]
        arms += [(f'{design}_mlp_{s}',mlp(s),X,Y) for s in [21,22,23]]
        if design=='paired':
            arms += [('paired_ridge_masked',ridge(),mask(X),Y),('paired_slope',ridge(),pair[0],pair[1])]
            arms += [(f'paired_mlp_masked_{s}',mlp(s),mask(X),Y) for s in [21,22,23]]
        for name,m,xx,yy in arms:
            st=time.time();m.fit(xx,yy);pred=predict(name,m,dx);rmse=np.sqrt(np.mean((pred-dy)**2,axis=0))
            receipt={'fit_rows':len(xx),'physical_query_rows':len(X),'dev_RMSE':rmse.tolist(),'fit_seconds':time.time()-st}
            if 'mlp' in name:
                e=m.regressor_.named_steps['mlpregressor'];receipt.update(epochs=int(e.n_iter_),optimizer_updates=int(e.n_iter_*np.ceil(len(xx)/256)),loss_curve=list(map(float,e.loss_curve_)))
            joblib.dump(m,R/f'{name}.joblib',compress=3);allrec[name]=receipt
            print(name,rmse.round(5),flush=True)
    (ROOT/'fit_receipts.json').write_text(json.dumps({'models':allrec,'allocations':design_receipts,'train_sha256':{str(int(d['seed'])):hashlib.sha256((ROOT/'data/train'/f"{int(d['seed'])}.npz").read_bytes()).hexdigest() for d in train},'dev_sha256':{str(int(d['seed'])):hashlib.sha256((ROOT/'data/dev'/f"{int(d['seed'])}.npz").read_bytes()).hexdigest() for d in dev}},indent=2)+'\n')
if __name__=='__main__':fit()
