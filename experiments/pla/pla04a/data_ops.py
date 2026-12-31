"""Data loading and fixed finite-menu decision metrics, separate from simulation/training."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
H=Path(__file__).resolve().parent;P=json.loads((H/'protocol.json').read_text())
GOALS=np.array(P['goals_relative_m'],float)
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def seeds(split):
 a,b=P['seeds'][split];return range(a,b+1)
def load(split):
 out=[]
 for s in seeds(split):
  f=H/'data'/split/f'{s}.npz'
  with np.load(f,allow_pickle=False) as d:out.append({k:d[k] for k in d.files})
  assert int(out[-1]['seed'])==s and str(out[-1]['split'])==split
 return out
def feature(d,prefix):
 i=d[prefix+'_init'];g=d['geometry'];a=d[prefix+'_action'];c=np.r_[i[:2]-i[2:4],np.sin(i[4]),np.cos(i[4]),g[:2]]
 x=np.concatenate([np.broadcast_to(c,(len(a),6)),a.reshape(len(a),8)],axis=1)
 return x.astype(np.float32)
def target(d,prefix):
 q=d[prefix+'_qpos'].astype(np.float64)
 z=q[:,:,20::20,:][:,:,:,[2,3,0,1]]-q[:,:,0:1,:][:,:,:,[2,3,0,1]]
 assert z.shape[-2:]==(8,4)
 return z.reshape(*z.shape[:2],32).astype(np.float32)
def data_arrays(ds):
 xs=[];ys=[]
 for d in ds:
  for t in ['support','query']:
   y=target(d,t);x=feature(d,t);xs.append(np.broadcast_to(x,y.shape[:2]+(x.shape[-1],)).reshape(-1,14));ys.append(y.reshape(-1,32))
 return np.concatenate(xs),np.concatenate(ys)
def losses(yq):
 # same external goals relative to object reset. shape regimes, actions, goal.
 xy=yq[...,-4:-2].astype(np.float64)
 return np.linalg.norm(xy[:,:,None,:]-GOALS[None,None,:,:],axis=-1)
def quality(d,ids=None):
 ys=target(d,'support');yq=target(d,'query');codes=d['codes'];r=losses(yq);r=r-r.min(1,keepdims=True)
 pairs=list(itertools.combinations(range(len(codes)) if ids is None else ids,2))
 assert pairs
 amb=[];weighted=[];w=[]
 for i,j in pairs:
  # pure one-shot minimax regret for each external goal
  wj=np.maximum(r[i],r[j]).min(0).mean()
  ambiguous=np.max(np.abs(ys[i]-ys[j]),axis=-1)<=.010+1e-12
  amb.append(ambiguous);weighted.append(ambiguous*wj);w.append(wj)
 return np.mean(amb,axis=0),np.mean(weighted,axis=0),np.mean(w)
def metrics(pred,yq):
 # prediction and actual shape N,6,32
 assert pred.shape==yq.shape and np.isfinite(pred).all()
 pred_xy=pred[...,-4:-2]; l=losses(yq);best=l.min(1)
 choices=np.linalg.norm(pred_xy[:,:,None,:]-GOALS[None,None,:,:],axis=-1).argmin(1)
 chosen=np.take_along_axis(l,choices[:,None,:],axis=1)[:,0]
 regret=chosen-best;assert regret.min()>=-1e-12
 res=(pred-yq).reshape(*pred.shape[:2],8,4)
 effect=pred_xy-pred_xy.mean(1,keepdims=True)-(yq[...,-4:-2]-yq[...,-4:-2].mean(1,keepdims=True))
 return {'choices':choices,'regrets_mm':regret*1000,'mean_regret_mm':regret.mean(1)*1000,'object_rmse_mm':np.sqrt(np.mean(res[...,:2]**2,axis=(1,2,3)))*1000,'pusher_rmse_mm':np.sqrt(np.mean(res[...,2:]**2,axis=(1,2,3)))*1000,'centered_action_effect_rmse_mm':np.sqrt(np.mean(effect**2,axis=(1,2)))*1000,'uniform_regret_mm':(l.mean(1)-best).mean(1)*1000,'oracle_cost_mm':best.mean(1)*1000}
