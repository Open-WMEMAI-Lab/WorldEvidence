import json,time
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from simulation import H,P,S,load,digest,verify_lock
MODES=['frozen','old','fresh','all','selective_features']
SCENARIOS=[('stable',0),('translation_only',2),('both_changed',3)]
def select_rows(ds,train=False):
 out={k:[] for k in ['seed','geom','code','oldcode','scenario','ood','oldx','oldr','fresh','truth','work']}
 for d in ds:
  q=d['q'];e=q[:,2:,-1,0]-[0,S['query_start_angle_rad']]
  for c in range(4):
   for sc,bit in SCENARIOS[:2] if train else SCENARIOS:
    o=c^bit
    for k,v in dict(seed=int(d['seed']),geom=d['geom'],code=c,oldcode=o,scenario=sc,ood=bool(d['ood']),oldx=q[o,0,S['state_sampling_steps'],0].ravel(),oldr=q[o,1,S['state_sampling_steps'],0].ravel(),fresh=q[c,0,S['state_sampling_steps'],0].ravel(),truth=e[c],work=d['work'][o,:2].sum()+d['work'][c,0].sum()).items():out[k].append(v)
 return {k:np.asarray(v) for k,v in out.items()}
def features(r,mode):
 z=[r['geom']]
 if mode in ['old','all']:z.append(r['oldx'])
 if mode in ['old','all','selective_features']:z.append(r['oldr'])
 if mode in ['fresh','all','selective_features']:z.append(r['fresh'])
 return np.concatenate(z,1)
def poly(x):return PolynomialFeatures(2,include_bias=True).fit_transform(x)
def interp(y,fs,qs):
 j=np.searchsorted(fs,qs,side='right')-1;j=np.clip(j,0,len(fs)-2);a=(qs-fs[j])/(fs[j+1]-fs[j])
 return y[:,j]*(1-a[None,:,None])+y[:,j+1]*a[None,:,None]
class Models:
 def __init__(self):self.z=dict(np.load(H/'models.npz',allow_pickle=False))
 def predict(self,family,mode,r,qs):
  z=self.z;x=(features(r,mode)-z[mode+'_mu'])/z[mode+'_std'];n=len(x);a=len(qs);parts=[]
  if family=='knn':
   yy=interp(z['y'],z['fs'],qs)
   for k in range(0,n,64):
    delta=x[k:k+64,None]-z[mode+'_bank'][None];dist=np.sum(delta**2,axis=-1);ids=np.argsort(dist,axis=1,kind='stable')[:,:12];parts.append(yy[ids].mean(1))
  else:
   for k in range(0,n,64):
    v=x[k:k+64];u=np.c_[np.repeat(v,a,axis=0),np.tile((qs-z['fmu'])/z['fstd'],len(v))]
    parts.append(((poly(u)@z[mode+'_W'])*z['ys']+z['ym']).reshape(len(v),a,2))
  return np.concatenate(parts)
def fit():
 assert not (H/'data'/'test').exists()
 verify_lock('protocol_simulation.sha256');verify_lock('analysis_code.sha256')
 ds=list(load('train'));r=select_rows(ds,True);fs=ds[0]['actions'][2:,1];y=r['truth'];ys=y.reshape(-1,2);ym=ys.mean(0);std=np.maximum(ys.std(0),[.001,.01]);n,a=y.shape[:2];z=dict(y=y,fs=fs,ym=ym,ys=std,fmu=fs.mean(),fstd=fs.std());params={}
 for mode in MODES:
  x=features(r,mode);mu=x.mean(0);floor=np.r_[[.001]*4,np.tile([.001,.01],(x.shape[1]-4)//2)];sd=np.maximum(x.std(0),floor);v=(x-mu)/sd
  q=np.c_[np.repeat(v,a,axis=0),np.tile((fs-fs.mean())/fs.std(),n)];phi=poly(q);W=np.linalg.solve(phi.T@phi+10*np.eye(phi.shape[1]),phi.T@((ys-ym)/std));z.update({mode+'_mu':mu,mode+'_std':sd,mode+'_bank':v,mode+'_W':W});params[mode]=dict(features=x.shape[1],ridge_coefficients=W.size,training_rmse_position_m=float(np.sqrt(np.mean((phi@W*std+ym-ys)[:,0]**2))),training_rmse_angle_rad=float(np.sqrt(np.mean((phi@W*std+ym-ys)[:,1]**2)))); print(mode,params[mode],flush=True)
 np.savez_compressed(H/'models.npz',**z)
 dev=list(load('development'));cand=np.array([.35,.50,.65,.80,1.0]);ydev=np.stack([d['q'][:,2:,-1,0,1]-S['query_start_angle_rad'] for d in dev]);rates=(100*np.abs(ydev[:,:,:,None]-cand).min(2)<=5).mean(0);goals=cand[np.all(rates>=.90,axis=0)];qual=len(goals)>0
 if not qual:goals=cand
 rec=dict(train_contexts=len(ds),train_history_rows=n,train_action_rows=n*a,dev_contexts=len(dev),candidate_goals_rad=cand.tolist(),dev_oracle_rates_by_code=rates.tolist(),goals_rad=goals.tolist(),dev_reach_pass=bool(qual),prior_rotation_damping=float(np.median(np.concatenate([d['levels'][1] for d in ds]))),model_sha256=digest(H/'models.npz'),models=params,train_hashes={str(d['seed']):digest(H/'data/train'/f"{d['seed']}.npz") for d in ds},dev_hashes={str(d['seed']):digest(H/'data/development'/f"{d['seed']}.npz") for d in dev})
 (H/'fit_receipt.json').write_text(json.dumps(rec,indent=2)+'\n');(H/'fit_receipt.sha256').write_text(digest(H/'fit_receipt.json')+'  fit_receipt.json\n'+digest(H/'models.npz')+'  models.npz\n');print('dev rates',rates,'goals',goals,'pass',qual,flush=True)
if __name__=='__main__':fit()
