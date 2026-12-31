"""Evaluate the prespecified primary test on independently seeded contexts without fitting a probe."""
import argparse,json,itertools,hashlib,csv
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import stats
from previous_native_loader import digest
HERE=Path(__file__).parent
def read(folder,s):
 with np.load(folder/f'{s}.npz',allow_pickle=False) as f:return {k:f[k] for k in f.files}
def holm(ps):
 m=len(ps);order=np.argsort(ps);out=np.empty(m);prior=0.
 for rank,i in enumerate(order):
  prior=max(prior,min(1.,(m-rank)*ps[i]));out[i]=prior
 return out.tolist()
def infer(x,margin=.003):
 x=np.asarray(x,float);n=len(x);mean=float(x.mean());sd=float(x.std(ddof=1));se=sd/np.sqrt(n)
 assert n>1 and se>0
 ci=lambda p:[mean-float(stats.t.ppf((1+p)/2,n-1))*se,mean+float(stats.t.ppf((1+p)/2,n-1))*se]
 p=float(2*stats.t.sf(abs(mean/se),n-1))
 lo=float(stats.t.sf((mean+margin)/se,n-1));hi=float(stats.t.cdf((mean-margin)/se,n-1))
 rng=np.random.default_rng(307999)
 b=x[rng.integers(0,n,(20000,n))].mean(1)
 return dict(n=n,mean=mean,sd=sd,t_ci95=ci(.95),bootstrap_ci95=np.quantile(b,[.025,.975]).tolist(),p_two_sided=p,t_ci90=ci(.90),equivalence_margin=margin,p_tost=max(lo,hi),equivalent=bool(max(lo,hi)<.05),context_values=x.tolist())
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE);p.add_argument('--allow-partial',action='store_true');args=p.parse_args()
 root=args.root;P=json.loads((root/'protocol.json').read_text());assert digest(root/'protocol.json')==(root/'protocol_frozen.sha256').read_text().split()[0]
 expected=P['test_seeds'];preds=root/'native';data=root/'data';out=root/'results';out.mkdir(exist_ok=True)
 rows=[];checks=0;balance=Counter();missing=[]
 for s in expected:
  if not (preds/f'{s}.npz').exists():missing.append(s);continue
  d=read(data,s);n=read(preds,s)
  assert str(n['data_sha256'])==digest(data/f'{s}.npz') and int(d['seed'])==s;checks+=1
  f=n['predicted_visual'];t=n['actual_visual'];seq=d['phase_regime'];assert f.shape==(4,7,4,5,384) and t.shape==(4,4,5,384) and np.isfinite(f).all() and np.isfinite(t).all();checks+=1
  for k in ['state','proprio','visual']:
   q=d['query_'+k][:,:,0];a=d['support_'+k][:,:,:,0]
   assert np.array_equal(q,np.broadcast_to(q[0,0],q.shape)) and np.array_equal(a,np.broadcast_to(a[:,0:1,0:1],a.shape));checks+=1
  for a in d['support_action']:
   assert not np.array_equal(a[0],a[1]) and sorted(map(tuple,a[0]))==sorted(map(tuple,a[1]));checks+=1
  r=d['regime'];assert np.allclose(d['support_physics'][...,-2:],np.broadcast_to(r[:,::-1][None,:,None,:],(4,4,2,2))) and np.allclose(d['query_physics'][...,-2:],np.broadcast_to(r[:,::-1][:,None,:],(4,4,2)));checks+=1
  assert seq[0]==seq[3] and {int(seq[0]^seq[1]),int(seq[1]^seq[2])}=={1,2};checks+=1
  assert np.allclose(f[0,0],n['frozen_visual'],rtol=1e-5,atol=1e-6) and np.allclose(f[1:,0],f[:-1,1],rtol=1e-5,atol=1e-6);checks+=1
  assert np.array_equal(n['update_counts'],[[0,1,1,1,1,1,j+1] for j in range(4)]) and np.all(n['update_delta_sq'][:,1:]>0);checks+=1
  true=t[...,-1,:].astype(float);pred=f[...,-1,:].astype(float)
  pairs=list(itertools.combinations(range(4),2))
  e=np.stack([((pred[:,:,None,i]-pred[:,:,None,j]-(true[None,None,:,i]-true[None,None,:,j]))**2).mean(-1) for i,j in pairs]).mean(0)
  # physical endpoint effect qualification, no filtering
  xy=d['query_state'][:,:,-1,2:4]
  row={'seed':s,'shape':str(d['shape']),'matched':float(np.mean([e[p,1,r] for p,r in enumerate(seq)])),'swapped':float(np.mean([e[p,2,r] for p,r in enumerate(seq)]))}
  row['primary']=row['swapped']-row['matched']
  stale=[];pres=[];sel=[]
  for p in [1,2]:
   r,old=int(seq[p]),int(seq[p-1]);bit=r^old;ca=3 if bit==1 else 4;pa=4 if bit==1 else 3
   stale.append(e[p,ca,r]-e[p,1,r]);pres.append(e[p,pa,r]-e[p,1,r]);sel.append((e[p,0,r]-e[p,1,r])-(e[p,0,old]-e[p,1,old]))
  r=int(seq[-1]);row.update(stale_cross=float(np.mean(stale)),preserved_cross=float(np.mean(pres)),selective_gain=float(np.mean(sel)),return_reset=float(e[3,5,r]-e[3,1,r]),return_equal_budget=float(e[3,6,r]-e[3,1,r]),damping_px=float(np.mean([np.linalg.norm(xy[i]-xy[j],axis=-1).mean() for i,j in [(0,1),(2,3)]])),friction_px=float(np.mean([np.linalg.norm(xy[i]-xy[j],axis=-1).mean() for i,j in [(0,2),(1,3)]])),support_contact=float((d['support_contacts'].sum(-1)>0).mean()),query_contact=float((d['query_contacts'].sum(-1)>0).mean()))
  balance[(str(d['shape']),tuple(seq))]+=1;rows.append(row)
 for f in preds.glob('identity*.json'):
  v=json.loads(f.read_text());assert v['checkpoint_sha256']==P['checkpoint_sha256'] and v['commit']==P['commit'] and v['protocol_sha256']==digest(root/'protocol.json');checks+=1
 if missing and not args.allow_partial:raise RuntimeError(f'Missing {len(missing)} contexts; inferential analysis prohibited until complete')
 if not missing:
  assert len(balance)==16 and set(balance.values())=={len(expected)//16};checks+=1
 assert rows
 keys=['stale_cross','preserved_cross','selective_gain','return_reset','return_equal_budget']
 result={'n_expected':len(expected),'n_completed':len(rows),'missing_seeds':missing,'checks_passed':checks,'protocol_sha256':digest(root/'protocol.json'),'status':'complete' if not missing else 'PARTIAL, descriptive only. No inferential statistics.','native_phase_arms':len(rows)*28,'gradient_updates':len(rows)*30,'simulated_trajectories':len(rows)*48,'rows':rows,'means':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ['seed','shape']}}
 if not missing:
  result['primary']=infer([r['primary'] for r in rows],P['statistical_plan']['minimum_effect_latent_mse'])
  secondary={k:infer([r[k] for r in rows]) for k in keys}
  for k,padj in zip(keys,holm([secondary[k]['p_two_sided'] for k in keys])):secondary[k]['holm_adjusted_p']=padj
  # TOST only predeclared for primary; do not report secondary equivalence tests.
  for d in secondary.values():
   for k in ['equivalence_margin','p_tost','equivalent','t_ci90']:d.pop(k)
  result['secondary']=secondary
 (out/'confirmatory.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 with (out/'context_metrics.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps({k:v for k,v in result.items() if k not in ['rows','secondary']},indent=2))
if __name__=='__main__':main()
