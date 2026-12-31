"""Verify exact source/restore trajectories, recompute native decisions, check source images."""
import hashlib,json,pathlib,numpy as np
from analyze import costs,scorers,thresh,evaluate,summarize
R=pathlib.Path(__file__).resolve().parent
data=R/'results/native_rollouts.npz';receipt=json.loads((R/'results/native_receipt.json').read_text());assert hashlib.sha256(data.read_bytes()).hexdigest()==receipt['rollout_sha256']
assert hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest()==receipt['protocol_sha256']
p=np.load(data,allow_pickle=False);h=p['horizons'];costs_by={};positions={}
for split,n in [('test',96),('calibration',64)]:
 q=p[split+'_qpos'];assert q.shape[:4]==(n,4,5,121)
 assert np.all(np.isfinite(q));assert np.array_equal(q[:,0],q[:,3])
 assert np.array_equal(q[:,:,:,0],np.broadcast_to(q[:,0:1,0:1,0],q[:,:,:,0].shape))
 positions[split]=q[:,:3,:,h,:][:,:,:,:,2:4].transpose(1,0,2,3,4)
 goals=q[:,0,0,0,2:4,None].transpose(0,2,1)+p['offsets'][None]
 costs_by[split]=costs(*positions[split],goals)
pa,ab=scorers(costs_by['calibration'],positions['calibration'])
assert np.all(pa<=ab+1e-9)
ch,*_=evaluate(costs_by['test'],thresh(pa),thresh(ab))
assert summarize(ch)==json.loads((R/'results/summary.json').read_text())['native']
selection=json.loads((R/'source_archive/selection.json').read_text());hashes={x['sample_id']:x['sha256'] for c in selection for x in c['samples']}
for i in [26111,54438]:
 fp=R/'source_archive/data/samples'/f'{i:05}.npz'
 assert hashlib.sha256(fp.read_bytes()).hexdigest()==hashes[i]
print('PASS native exact restoration, identical boundaries, summary recomputation, two original-source SHA-256 checks.')
