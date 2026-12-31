from native_budget import ROOT
from pathlib import Path
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import numpy as np,json,joblib
P=json.loads((ROOT/'branch_protocol.json').read_text())
def data(seeds,c):
 arrays=[np.load(ROOT/'branches'/f'{s}_{c}.npz') for s in seeds]
 return np.stack([a['features'] for a in arrays]),np.stack([a['outcomes'] for a in arrays])
def choose(scores,threshold=None,fixed=False):
 sel=[]
 for t,s in enumerate(scores):
  use=len(sel)<2 and ((t in [1,3]) if fixed else (s>=threshold or 4-t==2-len(sel)))
  if use:sel.append(t)
 assert len(sel)==2
 r=np.zeros(4,dtype=bool);r[sel]=True;return r
def score_tracking(x):return x[...,2:6].mean(-1)
def boot(d):
 d=np.asarray(d,dtype=float);r=np.random.default_rng(48296);return [float(d.mean()),*np.quantile(r.choice(d,(20000,len(d)),replace=True).mean(1),[.025,.975]).tolist()]
def main():
 x,y=data(P['source_seeds'],'nominal');n,f,k=x.shape;x=x.reshape(-1,k);d=(y[:,:,1]-y[:,:,0]).ravel()
 tree=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=5,max_features=.5,n_jobs=2,random_state=7017).fit(x,d)
 ridge=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x[:,2:6],d)
 bins={'tracking':float(np.median(score_tracking(x))),'ridge':float(np.median(ridge.predict(x[:,2:6]))),'benefit_tree':float(np.median(tree.predict(x)))}
 joblib.dump(tree,ROOT/'paired_benefit_tree.joblib');joblib.dump(ridge,ROOT/'paired_benefit_ridge.joblib')
 o={'train_instances':len(d),'train_nonzero_gain':int(np.sum(np.abs(d)>.01)),'thresholds':bins,'results':{}}
 for typ,seeds in [('source_shift',P['source_seeds']),('test',P['test_seeds'])]:
  for c in (['switch'] if typ=='source_shift' else ['nominal','switch']):
   x,y=data(seeds,c);delta=y[:,:,1]-y[:,:,0];shape=x.shape
   pred={'tracking':score_tracking(x),'ridge':ridge.predict(x.reshape(-1,k)[:,2:6]).reshape(shape[:2]),'benefit_tree':tree.predict(x.reshape(-1,k)).reshape(shape[:2])}
   sel={name:np.stack([choose(s,bins[name]) for s in v]) for name,v in pred.items()}
   sel['fixed']=np.repeat([[False,True,False,True]],len(seeds),axis=0)
   # oracle has same two-query budget, actual paired outcome labels are privileged
   opt=np.sort(delta,axis=1)[:,-2:].sum(1)
   v={k:(delta*b).sum(1) for k,b in sel.items()}
   o['results'][typ+':'+c]={'n':len(seeds),'positive_gain_fraction':float((delta>.01).mean()),'negative_gain_fraction':float((delta<-.01).mean()),'identical_fraction':float((np.abs(delta)<=.01).mean()),'oracle_gain':float(opt.mean()),'mean_gain':{k:float(a.mean()) for k,a in v.items()},'mean_regret':{k:float((opt-a).mean()) for k,a in v.items()},'gain_minus_fixed_bootstrap':{k:boot(a-v['fixed']) for k,a in v.items()},'prediction_mse':{k:float(np.mean((pred[k]-delta)**2)) for k in ['ridge','benefit_tree']},'selections':{k:p.astype(int).tolist() for k,p in sel.items()},'actual_deltas':delta.tolist()}
 (ROOT/'branch_analysis.json').write_text(json.dumps(o,indent=2));print(json.dumps({k:{i:j for i,j in v.items() if i not in ['selections','actual_deltas']} for k,v in o['results'].items()},indent=2))
if __name__=='__main__':main()
