"""Independently recompute real-dataset coverage and scores from saved arrays."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
ROOT=Path(__file__).parent
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
checks=[]
def check(label,p):
 if not p:raise AssertionError(label)
 checks.append(label)
d=ROOT/'robot_records';b=ROOT/'bridge_audit'
for folder in [d,b]:
 check(folder.name+' frozen protocol',digest(folder/'protocol.json')==(folder/'protocol_frozen.sha256').read_text().split()[0])
 p=json.loads((folder/'protocol.json').read_text())
 for name,sha in (p.get('source_files') or p['sources']).items():
  path=folder/'source'/name
  if path.exists():check(folder.name+' original file hash '+name,digest(path)==sha)
r=json.loads((d/'results.json').read_text())
raw=[dict(np.load(d/f'raw_numeric_{i}.npz',allow_pickle=False)) for i in range(2)]
check('DROID frame counts',r['source_frames']==[len(x['xyz']) for x in raw])
check('DROID episode counts',r['source_episodes']==[len(np.unique(x['episode_index'])) for x in raw])
check('DROID train/test episode split',not set(raw[0]['episode_index'])&set(raw[1]['episode_index']))
for h,rec in r['horizons'].items():
 x=dict(np.load(d/f'test_h{h}_predictions.npz',allow_pickle=False));e=x['episode'];u,ix,n=np.unique(e,return_index=True,return_counts=True)
 check('DROID '+h+' windows and episodes',len(e)==rec['test_windows'] and u.tolist()==rec['test_episode_ids'])
 for k,reported in rec['episode_errors'].items():
  v=((x[k]-x['target'])**2).mean(axis=1)
  recompute=np.add.reduceat(v,ix)/n
  check('DROID '+h+' '+k+' metric',np.allclose(recompute,reported,rtol=1e-9,atol=1e-12))
 # Exact action window sequence permutation in each episode, not just scalar equality.
 for start,count in zip(ix,n):
  z=x['actions'][start:start+count];q=x['crossed_actions'][start:start+count]
  check('DROID '+h+' action permutation '+str(int(e[start])),np.array_equal(q,np.roll(z,count//2,axis=0)))
 # independent raw target and action correspondence recomputation for all retained episodes
 rawtest=raw[1];ep=rawtest['episode_index'];_,st,ct=np.unique(ep,return_index=True,return_counts=True);offset={int(ep[i]):(i,c) for i,c in zip(st,ct)}
 for eid,j,c in zip(u,ix,n):
  start,count=offset[int(eid)];step=int(h);t=np.arange(1,count-step,step)
  check('DROID '+h+' raw target '+str(int(eid)),np.array_equal(x['target'][j:j+c],(rawtest['xyz'][start+t+step]-rawtest['xyz'][start+t]).astype(float)))
  check('DROID '+h+' raw actions '+str(int(eid)),np.array_equal(x['actions'][j:j+c],rawtest['velocity'][start+t[:,None]+np.arange(step)].reshape(c,3*step).astype(float)))
# Independent algebraic audit from archived float32 raw data.
res=json.loads((b/'results.json').read_text());all_e=[]
for i,row in enumerate(res['shards']):
 z=np.load(b/f'raw_numeric_{i}.npz',allow_pickle=False)
 s=z['state'];a=z['action'];ep=z['episode'];fr=z['frame'];ts=z['timestamp']
 mask=(ep[1:]==ep[:-1])&(fr[1:]==fr[:-1]+1)&(ts[1:]>ts[:-1])&np.isfinite(s[:-1]).all(1)&np.isfinite(s[1:]).all(1)&np.isfinite(a[:-1]).all(1)
 diff=(a[:-1,:6][mask].astype(float)-(s[1:,:6]-s[:-1,:6])[mask].astype(float))
 check('Bridge '+str(i)+' valid pair count',int(mask.sum())==row['valid_pairs'])
 check('Bridge '+str(i)+' action-displacement MSE',np.isclose(np.mean(diff**2),row['first6_action_minus_delta_mse'],rtol=1e-10))
 check('Bridge '+str(i)+' exact first3 fraction',np.isclose(np.mean((abs(diff[:,:3])<=1e-6).all(1)),row['first3_exact_1e-6'],rtol=1e-10))
 all_e.append(set(ep))
check('Bridge distinct source episode IDs',not all_e[0]&all_e[1])
out={'checks_passed':len(checks),'checks':checks,'scope':'Raw-array consistency and independent metric recomputation, not independent re-collection or robot counterfactuals.'}
(ROOT/'verified_robot_evidence.json').write_text(json.dumps(out,indent=2)+'\n')
print('PASS',len(checks))
