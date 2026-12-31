import pathlib,json,hashlib,numpy as np
R=pathlib.Path(__file__).resolve().parent;O=R/'results';f=np.load(O/'test.npz');t=f['target'];c=f['current'];s=json.loads((O/'test.json').read_text())['metrics'];rng=np.random.default_rng(2026122511);n=len(t);B=rng.integers(n,size=(10000,n))
def met(p,t,c):
 e=np.square(p-t).reshape(n,2,-1).sum(-1);wrong=np.square(p-t[:,::-1]).reshape(n,2,-1).sum(-1);cross=np.square(p[:,::-1]-t).reshape(n,2,-1).sum(-1)
 d=t[:,1]-t[:,0];dp=p[:,1]-p[:,0]
 return dict(accuracy=float((e<wrong).mean()),history_win=float((e<cross).mean()),nre=float(np.square(dp-d).sum()/np.square(d).sum()),endpoint_ratio=float(e.sum()/np.square(c-t).sum()))
for k,v in s.items():
 native_slot=k in ('slot_pred','slot_pred_swapped')
 m=met(f[k],f['slot_target'] if native_slot else t,f['slot_current'] if native_slot else c)
 for x,y in m.items():assert np.isclose(v[x],y,rtol=1e-6,atol=1e-8),(k,x,v[x],y)
assert hashlib.sha256((O/'residual_weights.npz').read_bytes()).hexdigest()==(O/'freeze.sha256').read_text()
tr=np.load(O/'training.npz');dv=np.load(O/'development.npz')
overlap={k:len(set(f['query_hash'])&set(v['query_hash'])) for k,v in [('train',tr),('development',dv)]}
ids={k:len(set(f['ids'])&set(v['ids'])) for k,v in [('train',tr),('development',dv)]}
assert not any(overlap.values())
comparisons={}
def accuracy(p,t):return (np.square(p-t).sum(-1)<np.square(p-t[:,::-1]).sum(-1)).mean(1)
for l,r in [('slot_readout','slot_readout_swapped'),('paired_residual','slot_readout'),('direct_residual','slot_readout'),('paired_residual','direct_residual'),('paired_residual','paired_residual_swapped')]:
 p,q=f[l],f[r];a=accuracy(p,t)-accuracy(q,t)
 dt=t[:,1]-t[:,0];dp=p[:,1]-p[:,0];dq=q[:,1]-q[:,0]
 err=(np.square(dp-dt)-np.square(dq-dt)).sum(-1);den=np.square(dt).sum(-1)
 ep=(np.square(p-t)-np.square(q-t)).sum((1,2));denep=np.square(t-c).sum((1,2))
 comparisons[l+' minus '+r]={'accuracy_pp':{'delta':float(100*a.mean()),'ci':(100*np.quantile(a[B].mean(1),[.025,.975])).tolist()},'nre':{'delta':float(err.sum()/den.sum()),'ci':np.quantile(err[B].sum(1)/den[B].sum(1),[.025,.975]).tolist()},'endpoint_ratio':{'delta':float(ep.sum()/denep.sum()),'ci':np.quantile(ep[B].sum(1)/denep[B].sum(1),[.025,.975]).tolist()}}
rec={'metrics_verified':len(s),'query_hash_overlap':overlap,'pair_id_overlap':ids,'test_pairs':n,'checkpoint_load':json.loads((R/'checkpoint_load.json').read_text()),'comparisons':comparisons}
(O/'verification.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec,indent=2))
