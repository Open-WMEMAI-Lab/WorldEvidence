"""Evaluate the frozen INTACT Direct controller on eight prespecified PreplayWM doubled-damping tasks with observed-response attenuation. Use H=5 and RH=5, zero search, and four plans of five blocks of five Gym steps. Both arms share inference diagnostics; the correction scales imagined displacement by the preceding observed response alignment."""
import argparse,hashlib,importlib.util,json,pathlib,sys,types
import numpy as np
import torch
import gymnasium as gym
from transformers import ViTConfig,ViTModel
R=pathlib.Path(__file__).resolve().parent
P=R.parent/'preplay_reacher'
sys.path.insert(0,str(P/'stablewm'))
sys.path.insert(0,str(R/'upstream'))
import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.dmcontrol');ns.__path__=[str(P/'stablewm/stable_worldmodel/envs/dmcontrol')];sys.modules[ns.__name__]=ns
spec=importlib.util.spec_from_file_location('author_ood',P/'upstream/preplaywm/ood_wrappers.py')
ood=importlib.util.module_from_spec(spec);spec.loader.exec_module(ood)
import jepa as J
import module as M
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def frozen(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
class HistoryFreeActor(M.IntentActionActor):
 """Author model-release MANIFEST declares exact [z,m,z*m] three slots."""
 def __init__(self):super().__init__(embed_dim=192,action_emb_dim=0,action_dim=10,hidden_dim=1024,depth=3)
 def actor_features(self,z,intent,prev_act_emb):
  assert z.shape==intent.shape
  return torch.cat([z,intent,z*intent],dim=-1)
def build():
 encoder=ViTModel(ViTConfig(hidden_size=192,num_hidden_layers=12,num_attention_heads=3,intermediate_size=768,image_size=224,patch_size=14),add_pooling_layer=False,use_mask_token=False)
 encoder.config.interpolate_pos_encoding=True
 predictor=M.ARPredictor(num_frames=3,input_dim=192,hidden_dim=192,output_dim=192,depth=6,heads=16,mlp_dim=2048,dim_head=64,dropout=.1,emb_dropout=0.)
 proj=lambda:M.MLP(input_dim=192,output_dim=192,hidden_dim=2048,norm_fn=torch.nn.BatchNorm1d)
 model=J.JEPA(encoder,predictor,M.Embedder(input_dim=10,emb_dim=192),proj(),proj(),HistoryFreeActor(),intent_mode='goal_displacement',predict_residual=False)
 path=R/'checkpoints/intact_goal_history_free_reacher_s0_p77_v1/weights_epoch_1.pt'
 assert sha(path)=='a51968d11733b8478cf524dedcbbcb430db9f6ea178fb2111d925db8b51c0ec4'
 state=torch.load(path,map_location='cpu',weights_only=True)
 print('archive type',type(state),'first keys',list(state)[:4],flush=True)
 # Checkpoint is a state_dict, optional explicit container allowed only if all keys match exactly.
 if 'state_dict' in state:state=state['state_dict']
 model.load_state_dict(state,strict=True)
 assert model.intent_actor.net[0].weight.shape[1]==576
 return model.eval().requires_grad_(False)
def pixels(x): 
 p=torch.from_numpy(x.copy()).permute(2,0,1).float()/255.
 assert p.shape[-2:]==(224,224)
 return (p-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
@torch.inference_mode()
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 model=build();modelhash=frozen(model);print('strict loaded',sum(x.numel() for x in model.parameters()),modelhash,flush=True)
 # Native INTACT and PreplayWM both use official LeWM Reacher dataset. Published
 # PREPLAY action-scaler mean/sd are used since INTACT refits full dataset, not bundled.
 scalep=P/'data/action_scalers_and_stats.json'
 stats=json.loads(scalep.read_text())['reacher'];mu=torch.tensor(stats['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(stats['action_scale'],dtype=torch.float32).repeat(5)
 path=P/'data/reacher_2c_ood_2x_damping.json';d=json.loads(path.read_text());assert sha(path)=='23a298c05343cd55a57784c72c36df5bf3e88875eb09feea7e45aaec70b0c799';assert len(d['tasks'])==50
 rawenv=gym.make(d['env_id'],disable_env_checker=True);raw=rawenv.unwrapped;env=ood.OODReacherWrapper(rawenv)
 encode=lambda rgb:model.encode({'pixels':pixels(rgb)[None,None]})['emb'][0,0]
 methods=['native_direct','observed_gain']
 ep=[];rows=[];frames={}
 for i in range(8):
  t=d['tasks'][i];goal=np.array(t['goal_qpos']);start=np.array(t['start_qpos']);startvel=np.array(t['start_qvel'])
  for method in methods:
   env.reset(seed=6026,options={'state':np.r_[goal,np.zeros(2)]})
   goal_rgb=raw.render().copy();goal_pixels=pixels(goal_rgb)[None,None]
   env.reset(seed=6026,options={'state':np.r_[start,startvel]});env.configure_ood(arc_theta=t['stop_center'],arc_half_ang=t['stop_half'],arc_r_min=t['barrier_r_min'],damping_mult=t['damping_mult'])
   phy=raw.env.physics;assert np.array_equal(phy.data.qpos,start)
   rgb=raw.render().copy();z=encode(rgb);statepath=[phy.data.qpos.copy().tolist()];previous=(torch.zeros(10)-mu)/sd
   alpha=1.;film=[rgb];basepredict=model.predict
   # Original Direct API, with a single real observed image at each replan.
   for g in range(4):
    info={'pixels':pixels(rgb)[None,None],'goal':goal_pixels,'action':previous[None,None]}
    gain=alpha if method=='observed_gain' else 1.
    if method=='observed_gain':
     def adjusted_predict(embedding,action_embedding):
      pred=basepredict(embedding,action_embedding)
      return embedding+gain*(pred-embedding)
     model.predict=adjusted_predict
    try:plan=model.get_action(info,horizon=5)[0]
    finally:model.predict=basepredict
    assert plan.shape==(5,10) and torch.isfinite(plan).all()
    for b,act in enumerate(plan):
     rawact=(act*sd+mu).reshape(5,2).clamp(-1,1).numpy(); executed=(torch.tensor(rawact.flatten())-mu)/sd
     # Same extra diagnostic by both policies. Estimate gain on the *executed*
     # normalized action, not the unclipped actor prediction. Only next plans use it.
     old=z; pred=basepredict(old[None,None],model.action_encoder(executed[None,None]))[0,-1]
     for a in rawact:env.step(a.astype(np.float64))
     rgb=raw.render().copy();z=encode(rgb)
     dp=pred-old;da=z-old;obs_ratio=float((dp@da)/(dp@dp+1e-8))
     if method=='observed_gain':alpha=.5*alpha+.5*float(np.clip(obs_ratio,.25,1.5))
     q=phy.data.qpos.copy();statepath.append(q.tolist());previous=executed
     rows.append(dict(task=i,method=method,group=g,block=b,used_gain=gain,observed_gain=obs_ratio,next_gain=alpha,action_normalized=act.tolist(),action_raw=rawact.tolist(),qpos=q.tolist(),goal_qpos_error_rad=float(np.linalg.norm(wrap(q-goal))),native_transition_mse=float((pred-z).square().mean()),corrected_transition_mse=float((old+gain*(pred-old)-z).square().mean())))
    if i==0:film.append(rgb)
   err=np.linalg.norm(wrap(np.asarray(statepath)-goal),axis=1)
   ep.append(dict(task=i,method=method,final_qpos_error_rad=float(err[-1]),min_qpos_error_rad=float(err.min()),final_success_at_0p15rad=bool(err[-1]<=.15),ever_success_at_0p15rad=bool(err.min()<=.15),state_trace=statepath))
   if i==0:frames[method]=np.stack(film);frames['goal']=goal_rgb
   print(i,method,'terminal',err[-1],'min',err.min(),flush=True)
 env.close();assert modelhash==frozen(model)
 ss={'source_suite':'reacher_2c_ood_2x_damping','source_suite_sha256':sha(path),'scaler_sha256':sha(scalep),'source_checkpoint_sha256':'a51968d11733b8478cf524dedcbbcb430db9f6ea178fb2111d925db8b51c0ec4','frozen_model_hash':modelhash,'tasks':list(range(8)),'budget':{'plans':4,'blocks_per_plan':5,'steps_per_block':5,'candidate_search':0},'methods':{},'note':'First eight PreplayWM physical 2x damping source tasks; history-free release actor from manifest [z,m,z*m] loaded strictly with source modules; uses PreplayWM published LeWM action scaling, not independently recomputed from raw HDF5; 0.15rad is local descriptive success; no hardware, no original task-distribution replication. Native Direct H5/RH5 (4 plans) and gain variant; same physical calls and additional diagnostic compute. Not the LeWM candidate-search selector. Actor predictions clip to simulator [-1,1].'}
 for m in methods:
  ee=[x for x in ep if x['method']==m];rr=[x for x in rows if x['method']==m]
  ss['methods'][m]={k:float(np.mean([e[k] for e in ee])) for k in ('final_qpos_error_rad','min_qpos_error_rad','final_success_at_0p15rad','ever_success_at_0p15rad')}
  ss['methods'][m].update({k:float(np.mean([r[k] for r in rr])) for k in ('native_transition_mse','corrected_transition_mse')})
 p=np.array([ep[2*i]['final_qpos_error_rad']-ep[2*i+1]['final_qpos_error_rad'] for i in range(8)]);boot=np.random.default_rng(20261225).choice(p,(20000,8),replace=True).mean(axis=1);ss['paired_reduction_rad']={'mean':float(p.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),'all_pairs':p.tolist()}
 (R/'summary.json').write_text(json.dumps(ss,indent=2));(R/'episodes.json').write_text(json.dumps(ep,indent=2));(R/'rows.json').write_text(json.dumps(rows));np.savez_compressed(R/'frames.npz',**frames);print(json.dumps(ss,indent=2),flush=True)
if __name__=='__main__':main()
