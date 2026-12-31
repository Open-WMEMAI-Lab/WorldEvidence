"""Exact public GOLeWM model API, pinned author checkpoint. Common menu evaluation."""
import pathlib,sys,os,hashlib,json,functools,importlib
import numpy as np
import torch
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
torch.set_num_threads(2);torch.set_num_interop_threads(1)
WEIGHT_HASH='bd5cbaa5d343139f9aad339422a9b8784e8985eeee54c53b0efa8394c77236b4'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def inst(q):
 if isinstance(q,list):return [inst(x) for x in q]
 if not isinstance(q,dict):return q
 if '_target_' not in q:return {k:inst(v) for k,v in q.items()}
 k=q['_target_'];mod,attr=k.rsplit('.',1);f=getattr(importlib.import_module(mod),attr)
 args={k:inst(v) for k,v in q.items() if not k.startswith('_')}
 return functools.partial(f,**args) if q.get('_partial_',False) else f(**args)
def load():
 ck=R/'ckpt'
 assert (ck/'weights_epoch_10.pt').stat().st_size==60773011 and sha(ck/'weights_epoch_10.pt')==WEIGHT_HASH
 x=inst(json.load(open(ck/'config.json')));sd=torch.load(ck/'weights_epoch_10.pt',map_location='cpu',weights_only=True)
 if 'state_dict' in sd:sd=sd['state_dict']
 if any(k.startswith('model.') for k in sd):sd={k.removeprefix('model.'):v for k,v in sd.items()}
 ret=x.load_state_dict(sd,strict=True);x.eval().requires_grad_(False);x.interpolate_pos_encoding=True
 receipt=dict(sha256=WEIGHT_HASH,keys=len(sd),parameters=sum(p.numel() for p in x.parameters()),torch=torch.__version__,missing_keys=ret.missing_keys,unexpected_keys=ret.unexpected_keys)
 (R/'checkpoint_load.json').write_text(json.dumps(receipt,indent=2));print(receipt,flush=True)
 return x
def transform(p):
 x=torch.from_numpy(np.ascontiguousarray(p)).permute(0,3,1,2).float()/255.
 x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
 return torch.nn.functional.interpolate(x,size=(192,192),mode='bilinear',align_corners=False,antialias=True)
def normalize(actions):
 x=json.load(open(R/'preplay_action_scalers.json'))['tworoom']
 return torch.from_numpy(((actions-x['action_mean'])/x['action_scale']).reshape(*actions.shape[:-2],10).astype(np.float32))
@torch.inference_mode()
def scores(m,initial,goal,actions,global_branch=False):
 # H=1 with candidate horizon 5, S proposals, no simulator states to model.
 assert initial.ndim==4 and goal.ndim==4 and actions.ndim==5 and actions.shape[-2:]==(5,2)
 B,S=actions.shape[:2]
 m.plan_with_global=global_branch
 a=normalize(actions)
 p=transform(initial)[:,None,None].expand(B,S,1,3,192,192)
 g=transform(goal)[:,None,None].expand(B,S,1,3,192,192)
 info={'pixels':p,'goal':g,'action':a}
 cost=m.get_cost(info,a)
 assert cost.shape==(B,S) and torch.isfinite(cost).all()
 return cost.numpy()
