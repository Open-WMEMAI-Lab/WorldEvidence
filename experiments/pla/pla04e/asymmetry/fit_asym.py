import json,hashlib,time
import numpy as np,joblib
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from gen_asym import ROOT,load,inputs,target
R=ROOT/'models';R.mkdir(exist_ok=True)
def masked(x):
    x=x.copy();x[:,5:8]=0;return x
def predict(name,m,x):
    return m.predict(masked(x) if name.startswith('blind') else x)
def reg(m):return TransformedTargetRegressor(regressor=m,transformer=StandardScaler())
def main():
    tr=list(load('train'));dev=list(load('dev'));assert len(tr)==64 and len(dev)==16
    X=np.concatenate([inputs(d).reshape(-1,11) for d in tr]);Y=np.concatenate([target(d).reshape(-1,5) for d in tr])
    dx=np.concatenate([inputs(d).reshape(-1,11) for d in dev]);dy=np.concatenate([target(d).reshape(-1,5) for d in dev]);receipts={}
    for kind in ['blind','angular']:
        xx=masked(X) if kind=='blind' else X
        arms=[(f'{kind}_ridge',reg(make_pipeline(StandardScaler(),PolynomialFeatures(degree=3,include_bias=False),StandardScaler(),Ridge(alpha=1))))]
        for seed in [31,32,33]:
            arms.append((f'{kind}_mlp_{seed}',reg(make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,64),activation='relu',solver='adam',batch_size=512,max_iter=80,random_state=seed,tol=0,n_iter_no_change=1000,early_stopping=False)))))
        for name,m in arms:
            now=time.time();m.fit(xx,Y);pred=predict(name,m,dx);rmse=np.sqrt(np.mean((pred-dy)**2,axis=0))
            r=dict(rows=len(X),seconds=time.time()-now,dev_RMSE=rmse.tolist(),X_sha256=hashlib.sha256(xx.tobytes()).hexdigest(),Y_sha256=hashlib.sha256(Y.tobytes()).hexdigest())
            if 'mlp' in name:
                net=m.regressor_.named_steps['mlpregressor'];r.update(epochs=int(net.n_iter_),optimizer_updates=int(net.n_iter_*np.ceil(len(X)/512)),loss_curve=list(map(float,net.loss_curve_)))
            receipts[name]=r;joblib.dump(m,R/f'{name}.joblib',compress=3);print(name,rmse.round(5),flush=True)
    (ROOT/'fit_receipts.json').write_text(json.dumps(dict(models=receipts,train_hashes={str(int(d['seed'])):hashlib.sha256((ROOT/'data/train'/f"{int(d['seed'])}.npz").read_bytes()).hexdigest() for d in tr}),indent=2)+'\n')
if __name__=='__main__':main()
