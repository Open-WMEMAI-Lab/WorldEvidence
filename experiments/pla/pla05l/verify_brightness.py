"""Recompute optional fixed diagnostic metrics and bootstrap intervals from archives."""
import pathlib,json,numpy as np,hashlib
R=pathlib.Path(__file__).resolve().parent
task=R/'results/cube_gripper_carry';o=task/'brightness_confirmation'
m=json.loads((o/'result.json').read_text());f=np.load(o/'predictions.npz');fit=np.load(o/'fit_hashes.npz');test=np.load(task/'test_predictions.npz')
assert hashlib.sha256((o/'weights.npz').read_bytes()).hexdigest()==(o/'freeze.sha256').read_text()
hash_overlap={k:len(set(f['query_hash'])&set(v)) for k,v in [('training',fit['train_hash']),('development',fit['dev_hash']),('public_test',test['hashes'])]}
id_overlap={k:len(set(f['ids'])&set(v)) for k,v in [('training',fit['train_ids']),('development',fit['dev_ids']),('public_test',test['ids'])]}
assert not any(hash_overlap.values()) and not any(id_overlap.values())
t=f['target'];c=f['current'];dt=t[:,1]-t[:,0];rng=np.random.default_rng(2026122507);B=rng.integers(len(t),size=(10000,len(t)))
def score(p):return (((p-t)**2).sum(-1)<((p-t[:,::-1])**2).sum(-1)).mean(1)
for k,v in m['metrics'].items():
 p=f[k];dp=p[:,1]-p[:,0]
 acc=score(p).mean();hw=(((p-t)**2).sum(-1)<((p[:,::-1]-t)**2).sum(-1)).mean()
 nre=np.square(dp-dt).sum()/np.square(dt).sum();endpoint=np.square(p-t).sum()/np.square(t-c).sum()
 for metric,val in [('accuracy',acc),('history_win',hw),('nre',nre),('endpoint_ratio',endpoint)]:assert np.isclose(v[metric],val,rtol=1e-12,atol=1e-12)
 assert np.isclose(v['official']['normalized_response_error'],nre,rtol=1e-12,atol=1e-12)
res={'metrics_verified':len(m['metrics']),'query_hash_overlap':hash_overlap,'pair_id_overlap':id_overlap,'unique_fresh_pairs':len(set(f['ids'])),'source':m['source'],'comparisons':{}}
for mode in ['clean','dark_history']:
 l=f['augment_dark__'+mode];r=f['duplicate_clean__'+mode]
 d=score(l)-score(r)
 res['comparisons'][mode]={'accuracy_difference_pp':float(100*d.mean()),'paired_bootstrap_95ci_pp':(100*np.quantile(d[B].mean(1),[.025,.975])).tolist()}
 for typ,e,den in [('nre',(np.square(l[:,1]-l[:,0]-dt)-np.square(r[:,1]-r[:,0]-dt)).sum(1),np.square(dt).sum(1)),('endpoint_ratio',(np.square(l-t)-np.square(r-t)).sum((1,2)),np.square(t-c).sum((1,2)))]:
  res['comparisons'][mode][typ]={'difference':float(e.sum()/den.sum()),'paired_bootstrap_95ci':np.quantile(e[B].sum(1)/den[B].sum(1),[.025,.975]).tolist()}
(o/'verification.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
