"""Fit CPU neural response models on training data and assess them on development data."""
import json,hashlib,time
import numpy as np
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from generate import ROOT,load,table,PROBES,ACTIONS
def code_inputs(g):
    return np.array([np.r_[g,c//2,c%2] for c in range(4)])
def rows(d,q=False):
    base=code_inputs(d['geometry']);t=table(d)
    if q:
        X=np.array([np.r_[b,p,a] for b in base for p in PROBES for a in ACTIONS])
        Y=np.stack([t['x'],t['w'],t['peak']],axis=-1).reshape(-1,3)
    else:
        X=np.array([np.r_[b,p] for b in base for p in PROBES])
        Y=np.concatenate([t['obs'],t['pw'][...,None]],axis=-1).reshape(-1,6)
    return X,Y
def predict(model,g,q=False):
    b=code_inputs(g)
    if q:
        X=np.array([np.r_[x,p,a] for x in b for p in PROBES for a in ACTIONS])
        return np.maximum(model.predict(X),0).reshape(4,len(PROBES),len(ACTIONS),3)
    X=np.array([np.r_[x,p] for x in b for p in PROBES])
    return np.maximum(model.predict(X),0).reshape(4,len(PROBES),6)
def fit():
    train=list(load('train'));dev=list(load('development'));assert len(train)==64 and len(dev)==16
    receipts={}
    for q in [False,True]:
        label='query' if q else 'probe';xs,ys=zip(*(rows(d,q) for d in train));X=np.concatenate(xs);Y=np.concatenate(ys)
        pipe=TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,64),random_state=45199,solver='adam',max_iter=50 if q else 250,batch_size=512 if q else 128,early_stopping=False,tol=0,n_iter_no_change=1000)),transformer=StandardScaler())
        start=time.time();pipe.fit(X,Y);yp=[];yt=[]
        for d in dev:
            _,y=rows(d,q);yt.append(y);yp.append(predict(pipe,d['geometry'],q).reshape(y.shape))
        rmse=np.sqrt(np.mean((np.concatenate(yp)-np.concatenate(yt))**2,axis=0))
        m=pipe.regressor_.named_steps['mlpregressor']
        receipts[label]=dict(rows=len(X),epochs=m.n_iter_,loss_curve=list(m.loss_curve_),dev_rmse=rmse.tolist(),seconds=time.time()-start)
        joblib.dump(pipe,ROOT/f'{label}_mlp.joblib')
        print(label,receipts[label]['rows'],m.n_iter_,rmse,flush=True)
    receipts['train_seeds']=[int(d['seed']) for d in train];receipts['development_seeds']=[int(d['seed']) for d in dev]
    receipts['train_hashes']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted((ROOT/'data/train').glob('*.npz'))}
    receipts['dev_hashes']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted((ROOT/'data/development').glob('*.npz'))}
    (ROOT/'fit_receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')
if __name__=='__main__':fit()
