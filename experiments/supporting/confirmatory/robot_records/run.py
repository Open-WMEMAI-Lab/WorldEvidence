from pathlib import Path
import json,hashlib, argparse
import numpy as np
import pyarrow.parquet as pq
from scipy import stats
HERE=Path(__file__).parent
P=json.loads((HERE/'protocol.json').read_text())
def digest(f):
 with f.open('rb') as b:return hashlib.file_digest(b,'sha256').hexdigest()
def extract():
 assert digest(HERE/'protocol.json')==(HERE/'protocol_frozen.sha256').read_text().split()[0]
 for i,(name,sha) in enumerate(P['source_files'].items()):
  f=HERE/'source'/name;assert digest(f)==sha
  cols=['episode_index','frame_index','timestamp','is_first','is_last','observation.state.cartesian_position','action.cartesian_velocity']
  t=pq.read_table(f,columns=cols)
  x={c:np.asarray(t[c]) for c in cols[:-2]}
  x['xyz']=np.stack(t[cols[-2]].to_numpy())[:,:3];x['velocity']=np.stack(t[cols[-1]].to_numpy())[:,:3]
  np.savez_compressed(HERE/f'raw_numeric_{i}.npz',**x)
  print('EXTRACTED',name,len(x['xyz']),len(np.unique(x['episode_index'])),flush=True)
def dataset(path,h):
 z=np.load(path);ep=z['episode_index'];st=z['xyz'];act=z['velocity'];fr=z['frame_index'];ts=z['timestamp'];first=z['is_first'];last=z['is_last'];u,idx,count=np.unique(ep,return_index=True,return_counts=True)
 rows=[];excluded=[]
 for e,b,n in zip(u,idx,count):
  sl=slice(b,b+n);aa=act[sl];ss=st[sl]
  if not (np.all(ep[sl]==e) and np.array_equal(fr[sl],np.arange(n)) and first[b] and last[b+n-1] and first[sl].sum()==last[sl].sum()==1):
   excluded.append([int(e),'frame_or_boundary']);continue
  if not (np.isfinite(ts[sl]).all() and np.all(np.diff(ts[sl])>0) and np.isfinite(aa).all() and np.isfinite(ss).all()):
   excluded.append([int(e),'nonfinite_or_timestamp']);continue
  t=np.arange(1,n-h,h);m=len(t)
  if m<2:excluded.append([int(e),'fewer_than_two_windows']);continue
  a=aa[t[:,None]+np.arange(h)].reshape(m,h*3);state=np.concatenate([ss[t],ss[t]-ss[t-1]],axis=-1)
  y=ss[t+h]-ss[t];mismatched=np.roll(a,m//2,axis=0)
  assert np.array_equal(np.sort(a,axis=0),np.sort(mismatched,axis=0))
  rows.append((int(e),state.astype(float),a.astype(float),mismatched.astype(float),y.astype(float)))
 return rows,excluded
def pack(rows):
 x=np.concatenate([r[1] for r in rows]);a=np.concatenate([r[2] for r in rows]);s=np.concatenate([r[3] for r in rows]);y=np.concatenate([r[4] for r in rows]);counts=np.array([len(r[4]) for r in rows]);e=np.repeat([r[0] for r in rows],counts);w=np.repeat(1./counts,counts);w*=len(w)/sum(w)
 return x,a,s,y,e,w,counts
def fit(x,y,w):
 m=np.average(x,axis=0,weights=w);sd=np.sqrt(np.average((x-m)**2,axis=0,weights=w));sd=np.where(sd>1e-10,sd,1)
 x=(x-m)/sd;ym=np.average(y,axis=0,weights=w);coef=np.linalg.solve(x.T@(w[:,None]*x)+np.eye(x.shape[1]),x.T@(w[:,None]*(y-ym)))
 return m,sd,ym,coef
def predict(model,x):
 m,s,y,c=model;return ((x-m)/s)@c+y
def aggregate(v,counts):
 ix=np.r_[0,np.cumsum(counts)[:-1]]
 return np.add.reduceat(v,ix)/counts
def summary(x):
 x=np.asarray(x,float);rng=np.random.default_rng(307991);boot=[]
 # batches avoid unnecessary memory use
 for _ in range(10):boot.extend(x[rng.integers(len(x),size=(1000,len(x)))].mean(1))
 return {'n':len(x),'mean':float(x.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'median':float(np.median(x))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--extract',action='store_true');a=p.parse_args()
 if a.extract:extract()
 # No pickle; check preserved raw artifact counts; splits are source episode IDs.
 z0=np.load(HERE/'raw_numeric_0.npz');z1=np.load(HERE/'raw_numeric_1.npz')
 assert not set(z0['episode_index'])&set(z1['episode_index'])
 res={'protocol_sha256':digest(HERE/'protocol.json'),'source_frames':[len(z0['xyz']),len(z1['xyz'])],'source_episodes':[len(np.unique(z0['episode_index'])),len(np.unique(z1['episode_index']))],'horizons':{}}
 for h in [P['primary_horizon']]+P['secondary_horizons']:
  tr,ex0=dataset(HERE/'raw_numeric_0.npz',h);te,ex1=dataset(HERE/'raw_numeric_1.npz',h)
  x,b,c,y,e,w,n=pack(tr);X,B,C,Y,E,W,N=pack(te)
  train={'match':fit(np.c_[x,b],y,w),'mistrain':fit(np.c_[x,c],y,w),'state':fit(x,y,w),'action':fit(b,y,w)}
  pred={'match':predict(train['match'],np.c_[X,B]),'mismatch_inference':predict(train['match'],np.c_[X,C]),'mismatch_training':predict(train['mistrain'],np.c_[X,B]),'state_only':predict(train['state'],X),'action_only':predict(train['action'],B),'constant_velocity':X[:,3:]*h,'zero':np.zeros_like(Y)}
  err={k:aggregate(((v-Y)**2).mean(-1),N) for k,v in pred.items()}
  summary0={k:summary(v) for k,v in err.items()};contrasts={k:summary(v-err['match']) for k,v in err.items() if k!='match'}
  # save test per-window actual inputs/target, predictions and episode errors
  np.savez_compressed(HERE/f'test_h{h}_predictions.npz',episode=E,state=X,actions=B,crossed_actions=C,target=Y,**pred)
  hrec={'train_episodes':len(tr),'test_episodes':len(te),'train_windows':len(y),'test_windows':len(Y),'excluded_train':ex0,'excluded_test':ex1,'absolute_mse':summary0,'paired_excess_over_matched':contrasts,'test_episode_ids':[r[0] for r in te],'episode_errors':{k:v.tolist() for k,v in err.items()}}
  res['horizons'][str(h)]=hrec
  print('HORIZON',h,'train/test',len(tr),len(te),'windows',len(y),len(Y),'paired excess',contrasts['mismatch_inference'],flush=True)
 (HERE/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
