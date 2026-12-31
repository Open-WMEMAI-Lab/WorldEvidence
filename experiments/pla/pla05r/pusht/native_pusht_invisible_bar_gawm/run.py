"""Official GAWM checkpoint, exact same previously frozen episode runner."""
import pathlib,sys,json,hashlib,torch,numpy as np
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'native_pusht_invisible_bar_full'));import run as common
P=json.loads((R/'protocol.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(common.R/'run.py')==P['same_episode_runner_sha256'] and sha(common.R/'protocol.json')==P['same_episode_protocol_sha256'];native=common.native
torch.set_num_threads(2);torch.set_num_interop_threads(1)
name='gawm';m,p=native.build(name);h=native.frozen(m);assert h=='eb193653fcc92a04f5949f5ada9df699e74d81d500b402c2724e68561c381f5f'
s=json.loads(native.stats.read_text())['pusht'];mu=torch.tensor(s['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(s['action_scale'],dtype=torch.float32).repeat(5)
out=R/'results'/name;out.mkdir(parents=True,exist_ok=True)
receipt=dict(model=name,checkpoint_sha256=native.sha(p),frozen_hash=h,parameters=sum(v.numel() for v in m.parameters()),source_sha256=sha(common.S),normalizer_sha256=native.sha(native.stats),wrapper_sha256=sha(native.wrapper),protocol_sha256=sha(R/'protocol.json'),runner_sha256=sha(R/'run.py'),same_episode_runner_sha256=sha(common.R/'run.py'),source_commit='c8e50746e4f21c660d6dfaec97d5164db541b1e6')
(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print('verified',receipt,flush=True)
for i in P['cases']:
 for c in P['conditions']:
  path=out/f'{c}_{i:02d}.json'
  if path.exists():continue
  torch.manual_seed(20261225)
  result,frames=common.episode(m,name,common.tasks[i],i,c,mu,sd);assert native.frozen(m)==h
  np.savez_compressed(path.with_suffix('.npz'),frames=frames);path.write_text(json.dumps(result));print(name,c,i,result['terminal_joint_position_error_px'],result['physical_success_final'],result['physical_success_ever'],result['physical_success_sustained_final10'],sum(result['hits']),flush=True)
