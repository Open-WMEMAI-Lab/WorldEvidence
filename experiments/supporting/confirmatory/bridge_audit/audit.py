from pathlib import Path
import json,hashlib
import numpy as np
import pyarrow.parquet as pq
HERE=Path(__file__).parent
P=json.loads((HERE/'protocol.json').read_text())
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert digest(HERE/'protocol.json')==(HERE/'protocol_frozen.sha256').read_text().split()[0]
out={'protocol_sha256':digest(HERE/'protocol.json'),'shards':[]}
for i,(name,sha) in enumerate(P['sources'].items()):
 f=HERE/'source'/name;assert digest(f)==sha
 t=pq.read_table(f,columns=['episode_index','frame_index','timestamp','observation.state','action'])
 ep=np.asarray(t['episode_index']);fr=np.asarray(t['frame_index']);ts=np.asarray(t['timestamp']);s=np.stack(t['observation.state'].to_numpy()).astype(np.float32);a=np.stack(t['action'].to_numpy()).astype(np.float32)
 assert s.shape==a.shape and s.shape[1]==7
 # preserve raw fields used by audit; no language/collector metadata copied.
 np.savez_compressed(HERE/f'raw_numeric_{i}.npz',episode=ep,frame=fr,timestamp=ts,state=s,action=a)
 candidate=(ep[:-1]==ep[1:]);valid=candidate&(np.diff(fr)==1)&(np.diff(ts)>0)&np.isfinite(s[:-1]).all(1)&np.isfinite(s[1:]).all(1)&np.isfinite(a[:-1]).all(1)
 d=(s[1:,:6]-s[:-1,:6])[valid].astype(float);x=a[:-1,:6][valid].astype(float);ids=ep[:-1][valid]
 err=x-d
 row={'file':name,'frames':len(ep),'episodes':len(np.unique(ep)),'candidate_pairs':int(candidate.sum()),'valid_pairs':int(valid.sum()),'excluded_pairs':int(candidate.sum()-valid.sum()),'first6_action_minus_delta_mse':float(np.mean(err**2)),'first3_action_minus_delta_mse':float(np.mean(err[:,:3]**2)),'first6_exact_1e-6':float(np.mean(np.max(abs(err),axis=1)<=1e-6)),'first3_exact_1e-6':float(np.mean(np.max(abs(err[:,:3]),axis=1)<=1e-6)),'first3_near_1e-4':float(np.mean(np.max(abs(err[:,:3]),axis=1)<=1e-4)),'per_axis_correlation':[float(np.corrcoef(x[:,j],d[:,j])[0,1]) for j in range(6)]}
 # Lag controls within episodes
 ok=valid[:-1]&valid[1:]
 for label,xa,da in [('preceding_delta',a[1:-1,:6][ok],(s[1:-1,:6]-s[:-2,:6])[ok]),('following_delta',a[:-2,:6][ok],(s[2:,:6]-s[1:-1,:6])[ok])]:
  row[label+'_mse']=float(np.mean((xa-da)**2))
 u,ix,c=np.unique(ids,return_index=True,return_counts=True);row['episode_macro_delta_mse']=float(np.mean(np.add.reduceat((err**2).mean(axis=1),ix)/c))
 np.savez_compressed(HERE/f'audit_{i}.npz',episode_ids=u,valid_window_count=c,episode_mse=np.add.reduceat((err**2).mean(axis=1),ix)/c)
 out['shards'].append(row)
 print(row,flush=True)
(HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
