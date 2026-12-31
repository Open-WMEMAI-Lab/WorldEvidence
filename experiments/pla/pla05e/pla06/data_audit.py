from pathlib import Path
import json,hashlib, numpy as np, pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import make_pipeline
import av
P=Path(__file__).resolve().parent
d=pq.read_table(P/'data/file-000.parquet').to_pandas()
assert len(d)==25650 and d.episode_index.nunique()==206
assert np.array_equal(d['index'],np.arange(len(d)))
for e,g in d.groupby('episode_index'):
 assert np.array_equal(g.frame_index,np.arange(len(g)))
 assert np.max(np.abs(g.timestamp-np.arange(len(g))/10))<1e-5
assert np.isfinite(np.stack(d.action)).all()
state=np.stack(d['observation.state']).astype('float64'); action=np.stack(d.action).astype('float64')
ys,xs=np.indices((96,96))
blue=[]; gray=[]; counts=[]
for frame in av.open(str(P/'data/file-000.mp4')).decode(video=0):
 a=frame.to_ndarray(format='rgb24').astype('int16'); r,g,b=a.transpose(2,0,1)
 # Thresholds specified based on the first training-frame palette. Do not use simulator hidden state as input.
 m=(b-r>85)&(b-g>45)&(b>160)
 k=(b-r>12)&(b-r<75)&(g-r>4)&(b-g>3)&(r>65)&(r<200)&(b<230)
 def center(m):
  n=m.sum()
  return np.array([xs[m].mean(),ys[m].mean()])*512/96 if n else np.full(2,np.nan)
 blue.append(center(m));gray.append(center(k));counts.append([m.sum(),k.sum()])
blue=np.stack(blue);gray=np.stack(gray);counts=np.stack(counts)
assert len(blue)==len(d)
err=np.linalg.norm(blue-state,axis=1)
ids=np.random.default_rng(47029).permutation(np.arange(206))
train,dev,test=ids[:144],ids[144:165],ids[165:]
np.savez_compressed(P/'data_features.npz',state=state,action=action,episode=d.episode_index.to_numpy(),frame=d.frame_index.to_numpy(),blue=blue,gray=gray,counts=counts,train=train,dev=dev,test=test)
results=[]
rng=np.random.default_rng(730)
for horizon in (1,5,10):
 for target in ('agent','object'):
  # Object target is color-mask centroid displacement, NOT ground truth rigid-body pose.
  st=state if target=='agent' else gray
  idx=np.arange(len(d)-horizon)
  idx=idx[(d.episode_index.to_numpy()[idx]==d.episode_index.to_numpy()[idx+horizon])]
  idx=idx[np.isfinite(st[idx]).all(1)&np.isfinite(st[idx+horizon]).all(1)&np.isfinite(gray[idx]).all(1)]
  ep=d.episode_index.to_numpy()[idx]
  start=np.c_[state[idx],gray[idx]]/512
  actions=np.stack([action[idx+i] for i in range(horizon)],1).reshape(len(idx),-1)/512
  end=(st[idx+horizon]-st[idx])/512
  tr=np.isin(ep,train);te=np.isin(ep,test)
  # Shuffle whole action windows in held-out and training cohorts separately.
  ptrain=rng.permutation(np.flatnonzero(tr)); ptest=rng.permutation(np.flatnonzero(te))
  full=make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=10))
  bad=make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=10))
  short=make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),Ridge(alpha=10))
  full.fit(np.c_[start[tr],actions[tr]],end[tr]);bad.fit(np.c_[start[tr],actions[ptrain]],end[tr]);short.fit(start[tr],end[tr])
  predictions={'matched':full.predict(np.c_[start[te],actions[te]]),'swapped_inference':full.predict(np.c_[start[te],actions[ptest]]),'shuffled_training':bad.predict(np.c_[start[te],actions[te]]),'state_only':short.predict(start[te]),'persistence':np.zeros_like(end[te])}
  mse={k:((v-end[te])**2).mean(1)*512**2 for k,v in predictions.items()}
  eps=ep[te];units=np.unique(eps)
  m={k:float(np.mean(v)) for k,v in mse.items()}
  delta=np.array([np.mean((mse['swapped_inference']-mse['matched'])[eps==e]) for e in units])
  ci=np.quantile(rng.choice(delta,(5000,len(delta)),replace=True).mean(1),[.025,.975])
  results.append(dict(horizon=horizon,target=target,n_train=int(tr.sum()),n_test=int(te.sum()),n_test_episodes=len(units),mse=m,paired_episode_delta=float(delta.mean()),ci=ci.tolist()))
  np.savez_compressed(P/f'data_diag_{target}_{horizon}.npz',idx=idx[te],episode=eps,target=end[te],**predictions)
summary=dict(revision='7628202a2180972f291ba1bc6723834921e72c19',frames=len(d),episodes=206,video_frames=len(blue),valid_blue=int(np.isfinite(err).sum()),blue_state_error_median=float(np.nanmedian(err)),blue_state_error_p95=float(np.nanpercentile(err,95)),valid_gray=int(np.isfinite(gray).all(1).sum()),results=results)
(P/'data_audit_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
