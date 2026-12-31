"""CPU diagnostic predictors for the reachability study."""
import json,time
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from simulation import H,P,S,load,digest,verify_hash
MODES=['frozen','old','fresh','full']
def sample(d):
 # qpos[regime,action,time,lane, pusher/block], exact displacement from reset
 return d['qpos'][:,:,S['sample_steps']].transpose(0,3,1,2,4).reshape(len(d['codes']),2,len(d['forces']),16).astype(np.float64)
def features(geom,old,fresh,mode):
 z=[np.asarray(geom)]
 if mode in ['old','full']:z.append(np.asarray(old).reshape(len(geom),32))
 if mode in ['fresh','full']:z.append(np.asarray(fresh).reshape(len(geom),16))
 return np.concatenate(z,axis=1)
def bank():
 ds=list(load('train')); g=np.concatenate([np.stack([d['hx'],d['gap']],1) for d in ds])
 z=np.concatenate([sample(d)[0] for d in ds])
 return g,z[:,:2],z[:,2],z[:,3:],ds[0]['forces'][3:]
def pol(z):
 return PolynomialFeatures(2,include_bias=True).fit_transform(z)
def interpolated(bank,train_forces,fs):
 a=np.searchsorted(train_forces,fs,side='right')-1;a=np.clip(a,0,len(train_forces)-2);r=(fs-train_forces[a])/(train_forces[a+1]-train_forces[a])
 return bank[:,a]*(1-r[None,:,None])+bank[:,a+1]*r[None,:,None]
class Predictors:
 def __init__(self):
  self.z=dict(np.load(H/'models.npz',allow_pickle=False))
 def predict(self,family,geom,old,fresh,mode,forces):
  x=features(geom,old,fresh,mode);z=self.z
  v=(x-z[mode+'_mean'])/z[mode+'_std']
  if family=='knn':
   diff=v[:,None]-z[mode+'_bank'][None];dist=np.sum(diff**2,axis=-1)
   # stable index ordering for ties
   ids=np.argsort(dist,axis=1,kind='stable')[:,:12]
   return interpolated(z['ybank'],z['train_forces'],np.asarray(forces))[ids].mean(axis=1)
  assert family=='ridge'
  n=len(v);na=len(forces);xq=np.concatenate([np.repeat(v,na,axis=0),np.tile((np.asarray(forces)-z['force_mean'])/z['force_std'],n)[:,None]],axis=1)
  return ((pol(xq)@z[mode+'_W'])*z['y_std']+z['y_mean']).reshape(n,na,16)
def rows(ds):
 # One row per context-regime-lane; old from regime 0 and fresh from actual regime.
 geom=[];old=[];fresh=[];truth=[];work=[];flags=[];code=[];seed=[];lane=[];regime=[];ood=[];flip=[]
 for d in ds:
  z=sample(d)
  for r in range(len(d['codes'])):
   for l in range(2):
    geom.append([d['hx'][l],d['gap'][l]]);old.append(z[0,l,:2]);fresh.append(z[r,l,2]);truth.append(z[r,l,3:])
    # total actually acquired old and fresh support work on BOTH lanes; equal across objective lanes
    work.append(float(d['abs_work_j'][0,:2].sum(dtype=np.float64)+d['abs_work_j'][r,2].sum(dtype=np.float64)))
    flags.append(d['codes'][r,l]!=d['codes'][0,l]);code.append(d['codes'][r,l]);seed.append(int(d['seed']));lane.append(l);regime.append(r);ood.append(bool(d['ood']));flip.append(int(d['flips'][l]))
 return {k:np.array(v) for k,v in locals().copy().items() if k in ['geom','old','fresh','truth','work','flags','code','seed','lane','regime','ood','flip']}
def predict_all(models,family,rows,fs):
 g,o,f=rows['geom'],rows['old'],rows['fresh'];p={}
 for mode in MODES:p[mode]=models.predict(family,g,o,f,mode,fs)
 # change score calibrated from old-only prediction at fresh probe, not queried outcome
 expected=models.predict(family,g,o,f,'old',[S['support_forces_N'][2]])[:,0]
 score=np.sqrt(np.mean((expected-f)**2,axis=1))*1000
 return p,score
def threshold(scores,flags):
 vals=np.unique(scores);ts=np.r_[np.nextafter(vals[0],-np.inf),(vals[1:]+vals[:-1])/2,vals[-1]]
 v=[(.5*((scores[flags]>t).mean()+(scores[~flags]<=t).mean()),t) for t in ts]
 return max(v)
def fit():
 assert not (H/'data'/'test').exists()
 verify_hash('protocol_and_simulation.sha256');verify_hash('analysis_code.sha256')
 g,o,f,y,fs=bank();n=len(g);a=len(fs)
 ys=y.reshape(-1,16);ym=ys.mean(0);ystd=np.maximum(ys.std(0),.001)
 z=dict(ybank=y,train_forces=fs,force_mean=fs.mean(),force_std=fs.std(),y_mean=ym,y_std=ystd)
 params={}
 for mode in MODES:
  x=features(g,o,f,mode);mu=x.mean(0);std=np.maximum(x.std(0),.001);v=(x-mu)/std
  xq=np.concatenate([np.repeat(v,a,axis=0),np.tile((fs-fs.mean())/fs.std(),n)[:,None]],axis=1)
  phi=pol(xq);gram=phi.T@phi;w=np.linalg.solve(gram+10*np.eye(gram.shape[0]),phi.T@((ys-ym)/ystd))
  z.update({mode+'_mean':mu,mode+'_std':std,mode+'_bank':v,mode+'_W':w})
  params[mode]={'features':len(mu),'ridge_coefficients':w.size,'train_rmse_mm':float(np.sqrt(np.mean((phi@w*ystd+ym-ys)**2))*1000)}
  print('fit',mode,params[mode],flush=True)
 np.savez_compressed(H/'models.npz',**z)
 dev=list(load('development'));r=rows(dev);fs=dev[0]['forces'][3:];truth=r['truth'][:,:,-1]*1000
 candidates=np.array([20,40,60,80,100,120,160,200]);rate=(np.abs(truth[:,:,None]-candidates).min(1)<=10).mean(0);goals=candidates[rate>=.90];pass_goal=len(goals)>0
 if not pass_goal:goals=candidates
 models=Predictors();gates={}
 for fam in ['knn','ridge']:
  _,score=predict_all(models,fam,r,fs);ba,t=threshold(score,r['flags']);gates[fam]={'threshold_mm':float(t),'dev_balanced_accuracy':float(ba)}
  print('gate',fam,gates[fam],flush=True)
 rec={'date':P['date'],'train_contexts':len(list(load('train'))),'train_lane_bank_rows':n,'train_lane_query_rows':n*a,'dev_contexts':len(dev),'dev_lane_regime_rows':len(r['seed']),'goals_mm':goals.tolist(),'dev_goal_candidates_mm':candidates.tolist(),'dev_oracle_reachability':rate.tolist(),'development_goal_selection_pass':bool(pass_goal),'gates':gates,'ridge':params,'knn_k':12,'models_sha256':digest(H/'models.npz'),'train_sha256':{str(i):digest(H/'data'/'train'/f'{i}.npz') for i in range(*[P['seeds']['train'][0],P['seeds']['train'][1]+1])},'dev_sha256':{str(d['seed']):digest(H/'data'/'development'/f"{d['seed']}.npz") for d in dev}}
 (H/'fit_receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
 (H/'fit_receipt.sha256').write_text(digest(H/'fit_receipt.json')+'  fit_receipt.json\n'+digest(H/'models.npz')+'  models.npz\n')
 print('goals',goals,rate,flush=True)
if __name__=='__main__':fit()
