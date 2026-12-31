"""Paired actual PushT closed loop from exact PreplayWM doubled-mass source starts.
Predeclared case indices 0..49, mass=1 counterfactual nominal and source mass=2.
100 commanded native Gym actions, fixed 4 replans, H=RH=5 model blocks, 5
primitive controls/block. Native INTACT zero-search actor; LeWM, GAWM, GOLeWM
same 8 bounded candidates per replan, one-pass exact model latent/slot cost,
not full author CEM. Baseline vs observation-only scalar transition gain.
Incremental output per *fully completed* episode; no promotion of incomplete arms.
"""
import argparse,collections,functools,hashlib,importlib,importlib.util,json,os,pathlib,sys,time,types
os.environ.setdefault("SDL_VIDEODRIVER","dummy");os.environ.setdefault("SDL_AUDIODRIVER","dummy");os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np,torch
from transformers import ViTConfig,ViTModel
R=pathlib.Path(__file__).resolve().parent;C=R.parent/'compare_runtime';A=R/'pla05q_audit';P=R/'weights';SWM=R/'stable_small'
suite=A/'source/suites/pusht_2c_ood_2x_mass.json';stats=R/'preplay_reacher/data/action_scalers_and_stats.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def loadmodule(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
sys.path.insert(0,str(SWM));import stable_worldmodel
# Avoid optional expert policy eager import without changing environment source.
ns=types.ModuleType('stable_worldmodel.envs.pusht');ns.__path__=[str(SWM/'stable_worldmodel/envs/pusht')];sys.modules[ns.__name__]=ns
from stable_worldmodel.envs.pusht.env import PushT
wrapper=A/'upstream_snippets/ood_wrappers.py'
if not wrapper.exists():wrapper=next(A.rglob('ood_wrappers.py'))
ood=loadmodule('preplay_author_ood',wrapper)
def frozen(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def vit(enc):
 e=ViTModel(ViTConfig(hidden_size=192,num_hidden_layers=12,num_attention_heads=3,intermediate_size=768,image_size=enc['image_size'],patch_size=enc['patch_size']),add_pooling_layer=False,use_mask_token=enc['use_mask_token'])
 e.config.interpolate_pos_encoding=True;return e
def inst(q):
 if isinstance(q,list):return [inst(x) for x in q]
 if not isinstance(q,dict):return q
 if '_target_' not in q:return {k:inst(v) for k,v in q.items()}
 k=q['_target_']
 if k=='stable_pretraining.backbone.utils.vit_hf':return vit(q)
 mod,attr=k.rsplit('.',1);f=getattr(importlib.import_module(mod),attr)
 args={k:inst(v) for k,v in q.items() if not k.startswith('_')}
 return functools.partial(f,**args) if q.get('_partial_',False) else f(**args)
GAWM_GLOBALS=['transformers.models.vit.modeling_vit.ViTLayer','transformers.models.vit.modeling_vit.ViTPatchEmbeddings','transformers.models.vit.modeling_vit.ViTMLP','torch.nn.modules.activation.Softmax','torch.nn.modules.linear.Linear','module.Attention','transformers.models.vit.modeling_vit.ViTAttention','jepa.JEPA','module.ConditionalBlock','module.FeedForward','transformers.models.vit.modeling_vit.ViTEmbeddings','transformers.activations.GELUActivation','module.ARPredictor','module.Embedder','torch.nn.modules.conv.Conv2d','module.MLP','torch.nn.modules.batchnorm.BatchNorm1d','torch.nn.modules.container.ModuleList','torch._C._nn.gelu','torch.nn.modules.activation.GELU','torch.nn.modules.normalization.LayerNorm','module.Transformer','torch.nn.modules.container.Sequential','torch.nn.modules.dropout.Dropout','torch.nn.modules.activation.SiLU','torch.nn.modules.linear.Identity','transformers.models.vit.configuration_vit.ViTConfig','transformers.models.vit.modeling_vit.ViTModel','torch.nn.modules.conv.Conv1d','module.StateProbe']
def build(name):
 ck=P/name
 if name=='lewm':
  p=ck/'weights.pt';assert sha(p)=='48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607'
  cfg=json.loads((ck/'config.json').read_text())
  mp=SWM/'stable_worldmodel/wm/lewm'
  M=loadmodule('lewm_author_module',mp/'module.py');J=loadmodule('lewm_author_main',mp/'lewm.py')
  kw=lambda k:{a:b for a,b in cfg[k].items() if a!='_target_'}
  mlp=lambda k:M.MLP(**{a:b for a,b in kw(k).items() if a!='norm_fn'},norm_fn=torch.nn.BatchNorm1d)
  m=J.LeWM(vit(cfg['encoder']),M.Predictor(**kw('predictor')),M.Embedder(**kw('action_encoder')),mlp('projector'),mlp('pred_proj'))
 elif name=='golewm':
  p=ck/'weights.pt';assert sha(p)=='79ce96de6f7e337351692f88b69bd784e15cbb09b601acd02636e9b42ec8d160'
  sys.path.insert(0,str(C/'golewm'));m=inst(json.loads((ck/'config.json').read_text()));m.plan_with_global=False
 elif name=='gawm':
  p=ck/'weights.ckpt';assert sha(p)=='dd818672a0274ba7bd6383ed9685c5ef2c164197fb0a69d68df05a01fb3cc7d9'
  sys.path.insert(0,str(C/'gawm')); names=torch.serialization.get_unsafe_globals_in_checkpoint(p);assert set(names)<=set(GAWM_GLOBALS),names
  obj=[]
  for t in names:
   module,attr=t.rsplit('.',1);obj.append(getattr(importlib.import_module(module),attr))
  with torch.serialization.safe_globals(obj):m=torch.load(p,map_location='cpu',weights_only=True)
  assert type(m).__module__=='jepa';m.use_state_planning=False
  m.eval().requires_grad_(False);return m,p
 elif name=='intact':
  sys.path.insert(0,str(C/'intact_pinned'));import jepa as J;import module as M
  p=C/'checkpoints/checkpoints/intact_goal_history_free_pusht_s0_p77_v1/weights_epoch_1.pt';assert sha(p)=='a90b17296f1f4fb53771b5d0abb1aeb5f4d9b63d39aed9a893f1c71f60b5a984'
  class HistoryFreeActor(M.IntentActionActor):
   def __init__(self):super().__init__(embed_dim=192,action_emb_dim=0,action_dim=10,hidden_dim=1024,depth=3)
   def actor_features(self,z,intent,prev_act_emb):return torch.cat([z,intent,z*intent],dim=-1)
  predictor=M.ARPredictor(num_frames=3,input_dim=192,hidden_dim=192,output_dim=192,depth=6,heads=16,mlp_dim=2048,dim_head=64,dropout=.1,emb_dropout=0.)
  mlp=lambda:M.MLP(input_dim=192,output_dim=192,hidden_dim=2048,norm_fn=torch.nn.BatchNorm1d)
  m=J.JEPA(vit(dict(image_size=224,patch_size=14,use_mask_token=False)),predictor,M.Embedder(input_dim=10,emb_dim=192),mlp(),mlp(),HistoryFreeActor(),intent_mode='goal_displacement',predict_residual=False)
 else:raise ValueError(name)
 sd=torch.load(p,map_location='cpu',weights_only=True)
 if 'state_dict' in sd:sd=sd['state_dict']
 if any(k.startswith('model.') for k in sd):sd={k.removeprefix('model.'):v for k,v in sd.items()}
 m.load_state_dict(sd,strict=True);m.eval().requires_grad_(False);return m,p
def pix(x,name):
 p=torch.from_numpy(np.asarray(x).copy()).permute(2,0,1).float()/255
 p=(p-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
 if name=='golewm':p=torch.nn.functional.interpolate(p[None],size=(192,192),mode='bilinear',align_corners=False,antialias=True)[0]
 assert p.shape[1:]==((192,192) if name=='golewm' else (224,224)),p.shape
 return p[None,None]
def latent(m,x,name):
 info=m.encode({'pixels':pix(x,name)})
 return info['slots' if name=='golewm' else 'emb'][0,-1].detach()
def choose(m,z,goal,name,case,group,gain,mu,sd,last,rawimg,goalimg):
 if name=='intact':
  original=m.predict
  if gain!=1.:
   def modified(emb,act):return emb+gain*(original(emb,act)-emb)
   m.predict=modified
  try:plan=m.get_action({'pixels':pix(rawimg,name),'goal':pix(goalimg,name),'action':last[None,None]},horizon=5)[0]
  finally:m.predict=original
  assert plan.shape==(5,10)
  return plan.reshape(5,10),None,None
 # Frozen smooth proposal bank independent of model/state; exact same RNG
 # per case and replan in both physical conditions/arms. Zero candidate included.
 rng=np.random.default_rng(20261225+case*100+group)
 primitive=rng.normal(0,.30,(8,5,2)).clip(-1,1).astype(np.float32);primitive[0]=0.
 raw=np.repeat(primitive[:,:,None,:],5,axis=2).reshape(8,5,10)
 bank=(torch.from_numpy(raw)-mu)/sd
 emb=z[None,None].expand((8,1)+tuple(z.shape)).clone();act=[]
 for k in range(5):
  act.append(bank[:,k]);u=torch.stack(act[-3:],dim=1)
  old=emb[:,-1];pred=m.predict(emb[:,-3:],m.action_encoder(u))[:,-1]
  pred=old+gain*(pred-old)
  emb=torch.cat([emb,pred[:,None]],dim=1)
 scores=(emb[:,-1]-goal).square().flatten(1).mean(-1)
 assert torch.isfinite(scores).all()
 # GOLeWM default slot squared mean, LeWM/GAWM default latent squared sum:
 # mean vs sum positive constant, identical argmin.
 k=int(scores.argmin());return bank[k],scores.tolist(),k
@torch.inference_mode()
def episode(m,name,t,case,mass,method,mu,sd):
 raw=PushT(resolution=224);env=ood.OODPushTWrapper(raw)
 try:
  env.reset(seed=260625,options={'state':np.asarray(t['start_state'],float),'goal_state':np.asarray(t['goal_state'],float)})
  env.configure_ood(bar_center=None,bar_normal=None,mass_mult=mass)
  start=raw._get_obs().copy();goal=np.array(t['goal_state'])
  assert np.all(np.isfinite(start)) and np.linalg.norm(start[:4]-np.asarray(t['start_state'])[:4])<10.,(start,t['start_state'])
  # Native _set_state advances Pymunk 0.01s; use and record committed post-reset state rather than silently force requested state.
  goalimg=raw._goal.copy();rgb=raw.render().copy();z=latent(m,rgb,name);zg=latent(m,goalimg,name)
  st=[start.tolist()];controls=[];rows=[];hits=[];film=[rgb];alpha=1.;last=(torch.tensor(np.asarray(t['init_prev_actions_raw']).flatten(),dtype=torch.float32)-mu)/sd;calls=0;wall=0.
  for g in range(4):
   gain=alpha if method=='observed_gain' else 1.
   now=time.perf_counter();plan,score,chosen=choose(m,z,zg,name,case,g,gain,mu,sd,last,rgb,goalimg);wall+=time.perf_counter()-now
   assert torch.isfinite(plan).all()
   for b,cmd in enumerate(plan):
    action=(cmd*sd+mu).reshape(5,2).clamp(-1,1).numpy();executed=(torch.tensor(action.flatten())-mu)/sd
    before=z;original=m.predict(before[None,None],m.action_encoder(executed[None,None]))[0,-1]
    for ac in action:
     h=env.ood_hits;env.step(ac.astype(np.float32));controls.append(ac.tolist());st.append(raw._get_obs().copy().tolist());hits.append(env.ood_hits-h);calls+=1
    rgb=raw.render().copy();z=latent(m,rgb,name)
    dp=(original-before).flatten();dy=(z-before).flatten();ratio=float((dp@dy)/(dp@dp+1e-8))
    if method=='observed_gain':alpha=.5*alpha+.5*np.clip(ratio,.25,1.5)
    rows.append(dict(group=g,block=b,gain=float(gain),next_gain=float(alpha),observed_gain=ratio,latent_native_mse=float((original-z).square().mean()),latent_corrected_mse=float((before+gain*(original-before)-z).square().mean()),candidate_scores=score if b==0 else None,chosen_candidate=chosen if b==0 else None,normalized_plan_block=cmd.tolist()))
    last=executed
   film.append(rgb)
  assert calls==100 and len(st)==101
  ss=np.asarray(st);pos=np.linalg.norm(ss[:,:4]-goal[:4],axis=1);ang=np.abs((ss[:,4]-goal[4]+np.pi)%(2*np.pi)-np.pi)
  native=[raw.eval_state(goal,x) for x in ss];success=np.array([bool(q[0]) for q in native]);dist=np.array([float(q[1]) for q in native])
  return dict(model=name,case=case,mass=mass,method=method,primitive_steps=calls,physical_success_final=bool(success[-1]),physical_success_ever=bool(success.any()),terminal_native_distance=float(dist[-1]),terminal_joint_position_error_px=float(pos[-1]),minimum_joint_position_error_px=float(pos.min()),terminal_block_center_error_px=float(np.linalg.norm(ss[-1,2:4]-goal[2:4])),terminal_block_angle_error_rad=float(ang[-1]),mean_native_transition_mse=float(np.mean([x['latent_native_mse'] for x in rows])),mean_corrected_transition_mse=float(np.mean([x['latent_corrected_mse'] for x in rows])),requested_source_start=t['start_state'],source_start=start.tolist(),source_goal=goal.tolist(),actual_mass=float(raw.block.mass),actual_moment=float(raw.block.moment),controls=controls,states=st,hits=hits,rows=rows,planning_wall_seconds=wall,model_rollout_candidates_per_plan=0 if name=='intact' else 8,model_rollout_blocks_per_plan=5,model_replans=4),np.stack(film+[goalimg])
 finally:env.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True,choices=['lewm','golewm','gawm','intact']);ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=2);ap.add_argument('--method',choices=['both','native','observed_gain'],default='both');args=ap.parse_args()
 torch.set_num_threads(2);torch.set_num_interop_threads(1);assert 0<=args.start<args.stop<=50
 name=args.model;m,p=build(name);h=frozen(m);print('loaded',name,'params',sum(v.numel() for v in m.parameters()),'source weight SHA',sha(p),'frozen hash',h,flush=True)
 s=json.loads(stats.read_text())['pusht'];mu=torch.tensor(s['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(s['action_scale'],dtype=torch.float32).repeat(5)
 t=json.loads(suite.read_text())['tasks'];assert len(t)==50
 out=R/'results'/name;out.mkdir(parents=True,exist_ok=True)
 (out/'checkpoint_receipt.json').write_text(json.dumps(dict(model=name,weights_sha256=sha(p),frozen_hash=h,parameters=sum(v.numel() for v in m.parameters()),task_suite_sha256=sha(suite),scaler_sha256=sha(stats),wrapper_sha256=sha(wrapper),environment_source_sha256=sha(SWM/'stable_worldmodel/envs/pusht/env.py')),indent=2))
 methods=['native','observed_gain'] if args.method=='both' else [args.method]
 for case in range(args.start,args.stop):
  for mass in [1.,2.]:
   for method in methods:
    path=out/f'case{case:02d}_mass{int(mass)}_{method}.json'
    if path.exists():continue
    x,f=episode(m,name,t[case],case,mass,method,mu,sd);assert frozen(m)==h
    path.write_text(json.dumps(x));np.savez_compressed(path.with_suffix('.npz'),frames=f)
    print(case,mass,method,'terminal position',x['terminal_joint_position_error_px'],'success',x['physical_success_final'],flush=True)
if __name__=='__main__':main()
