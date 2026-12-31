"""Evaluate a bounded closed-loop correction with the frozen released Reacher checkpoint on eight prespecified PreplayWM doubled-damping tasks. Each arm uses 25 candidate blocks, a one-step native latent endpoint objective and 20 blocks per task under identical seeds. Scale predicted displacement using the preceding observed transition."""
import os, sys, json, hashlib, pathlib, types, importlib.util, argparse, time
import numpy as np
import torch
import gymnasium as gym
from transformers import ViTConfig,ViTModel
from PIL import Image
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R/'stablewm'))
import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.dmcontrol');ns.__path__=[str(R/'stablewm/stable_worldmodel/envs/dmcontrol')];sys.modules[ns.__name__]=ns
def load_file(name,p):
 sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
ood=load_file('author_ood',R/'upstream/preplaywm/ood_wrappers.py')
idm_module=load_file('author_idm',R/'upstream/preplaywm/idm.py')
lewm_path=R/'stablewm/stable_worldmodel/wm/lewm'
N=load_file('author_lewm',lewm_path/'lewm.py');M=load_file('author_module',lewm_path/'module.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frozen(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def build():
 cfg=json.loads((R/'lewm/config.json').read_text());enc=cfg['encoder'];assert enc['size']=='tiny'
 encoder=ViTModel(ViTConfig(hidden_size=192,num_hidden_layers=12,num_attention_heads=3,intermediate_size=768,image_size=enc['image_size'],patch_size=enc['patch_size']),add_pooling_layer=False,use_mask_token=enc['use_mask_token']);encoder.config.interpolate_pos_encoding=True
 kw=lambda k:{a:b for a,b in cfg[k].items() if a!='_target_'}
 mlp=lambda k:M.MLP(**{a:b for a,b in kw(k).items() if a!='norm_fn'},norm_fn=torch.nn.BatchNorm1d)
 wm=N.LeWM(encoder,M.Predictor(**kw('predictor')),M.Embedder(**kw('action_encoder')),mlp('projector'),mlp('pred_proj'))
 w=R/'lewm/weights.pt';assert sha(w)=='eb70b1fd5409f8f81875d62f5ee5a20dd220a3128a477de66b5760f475f0f469';wm.load_state_dict(torch.load(w,map_location='cpu',weights_only=True),strict=True)
 f=R/'data/reacher_block_idm.pt';assert sha(f)=='1f51502fbf1f9e7e28e44b58f2f7187bc41d765d06d63e73e6a6719f5e8844fd';v=torch.load(f,map_location='cpu',weights_only=True)
 idm=idm_module.BlockLatentIDM(latent_dim=v['latent_dim'],action_block_dim=v['action_block_dim'],hidden=v['idm_hidden'])
 lo=torch.as_tensor(v['a_min'],dtype=torch.float32).reshape(-1);hi=torch.as_tensor(v['a_max'],dtype=torch.float32).reshape(-1)
 idm.load_state_dict(v['idm_state'],strict=True)
 return wm.eval().requires_grad_(False),idm.eval().requires_grad_(False),lo,hi
@torch.inference_mode()
def encode(wm,pix):
 p=torch.from_numpy(pix.copy()).permute(2,0,1).float()/255.
 p=(p-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
 return wm.encode({'pixels':p[None,None]})['emb'][0,0].detach()
def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
@torch.inference_mode()
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1)
 wm,idm,lo,hi=build();h0=frozen(wm);i0=frozen(idm);print('strict loaded',sum(x.numel() for x in wm.parameters()),sum(x.numel() for x in idm.parameters()),flush=True)
 stats=json.loads((R/'data/action_scalers_and_stats.json').read_text())['reacher'];mu=torch.tensor(stats['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(stats['action_scale'],dtype=torch.float32).repeat(5)
 low=torch.maximum((-1.-mu)/sd,lo);high=torch.minimum((1.-mu)/sd,hi);assert low.shape==(10,)
 p=R/'data/reacher_2c_ood_2x_damping.json';d=json.loads(p.read_text());assert len(d['tasks'])==50
 rawenv=gym.make(d['env_id'],disable_env_checker=True);raw=rawenv.unwrapped;env=ood.OODReacherWrapper(rawenv)
 methods=['native_endpoint','observed_gain']
 rows=[];episodes=[];frames={}
 for taskidx in range(8):
  task=d['tasks'][taskidx]
  goal=np.array(task['goal_qpos']);start=np.array(task['start_qpos']);startvel=np.array(task['start_qvel'])
  for method in methods:
   env.reset(seed=6026,options={'state':np.r_[goal,np.zeros(2)]})
   goal_rgb=raw.render().copy();zg=encode(wm,goal_rgb)
   env.reset(seed=6026,options={'state':np.r_[start,startvel]});env.configure_ood(arc_theta=task['stop_center'],arc_half_ang=task['stop_half'],arc_r_min=task['barrier_r_min'],damping_mult=task['damping_mult'])
   phy=raw.env.physics;assert np.array_equal(phy.data.qpos,start)
   rgb=raw.render().copy();z=encode(wm,rgb);hist=[z,z,z];zero=(torch.zeros(10)-mu)/sd;past=[zero,zero];alpha=1.;path=[phy.data.qpos.copy().tolist()];actual_frames=[rgb];goals=[]
   for step in range(20):
    # 9 scale-controlled IDM proposals (same policy/IDM for both), 16 seeded perturbations.
    v=zg-z; frac=torch.linspace(.1,.9,9)[:,None];target=z[None]+frac*v[None]
    ac=idm(z[None].expand(9,-1),target)
    direct=idm(z[None],zg[None])[0];seed=602600+taskidx*100+step
    gen=torch.Generator().manual_seed(seed);noise=torch.randn((16,10),generator=gen)*.35
    actions=torch.cat([ac,direct[None]+noise]).clamp(low,high)
    H=torch.stack(hist).expand(25,-1,-1);u=torch.cat([torch.stack(past).expand(25,-1,-1),actions[:,None]],1);pred=wm.predict(H,wm.action_encoder(u))[:,-1]
    # One common scalar fit to the previous actually observed latent displacement.
    # Frozen protocol: clip [.25,1.5], EMA half old and half latest estimate.
    score=((z[None]+alpha*(pred-z[None])-zg[None])**2).mean(-1);best=int(score.argmin());chosen=actions[best];predchosen=pred[best]
    rawact=(chosen*sd+mu).reshape(5,2).numpy()
    assert np.max(np.abs(rawact))<1.00001
    for action in rawact:env.step(action.astype(np.float64))
    rgb=raw.render().copy();zn=encode(wm,rgb);q=phy.data.qpos.copy();path.append(q.tolist())
    pd=predchosen-z;ad=zn-z;ratio=float((pd@ad)/(pd@pd+1e-8));used=alpha
    if method=='observed_gain':alpha=.5*alpha+.5*float(np.clip(ratio,.25,1.5))
    rows.append({'task':taskidx,'method':method,'block':step,'gain_used':used,'observed_gain':ratio,'alpha_next':alpha,'raw_commands':rawact.tolist(),'qpos':q.tolist(),'goal_qpos_error_rad':float(np.linalg.norm(wrap(q-goal))),'predicted_endpoint_error':float((predchosen-zg).square().mean()),'native_transition_mse':float((predchosen-zn).square().mean()),'corrected_transition_mse':float((z+used*(predchosen-z)-zn).square().mean())})
    z=zn;hist=[hist[1],hist[2],z];past=[past[1],chosen]
    if taskidx==0 and step in [4,9,14,19]:actual_frames.append(rgb)
   errs=np.linalg.norm(wrap(np.asarray(path)-goal),axis=1)
   episodes.append({'task':taskidx,'method':method,'final_qpos_error_rad':float(errs[-1]),'min_qpos_error_rad':float(errs.min()),'final_success_at_0p15rad':bool(errs[-1]<=.15),'ever_success_at_0p15rad':bool(errs.min()<=.15),'state_trace':path})
   if taskidx==0:frames[method]=np.stack(actual_frames)
   print(taskidx,method,'terminal',errs[-1],'minimum',errs.min(),flush=True)
 env.close();assert frozen(wm)==h0 and frozen(idm)==i0
 summary={'source_suite':'reacher_2c_ood_2x_damping','source_suite_sha256':sha(p),'tasks':list(range(8)),'methods':{},'baseline_caveat':'Budget-limited one-step original native checkpoint + author IDM selector, not full PreplayWM graph/CEM published baseline. Success radius 0.15 rad is declared local descriptive metric.','checkpoints':{'lewm_sha256':sha(R/'lewm/weights.pt'),'idm_sha256':sha(R/'data/reacher_block_idm.pt'),'frozen_model_hash':h0,'frozen_idm_hash':i0},'budgets':{'candidates_per_block':25,'blocks':20,'physical_actions_per_block':5,'tasks_per_arm':8}}
 for method in methods:
  e=[a for a in episodes if a['method']==method];rr=[a for a in rows if a['method']==method]
  summary['methods'][method]={'mean_terminal_qpos_error_rad':float(np.mean([a['final_qpos_error_rad'] for a in e])),'mean_min_qpos_error_rad':float(np.mean([a['min_qpos_error_rad'] for a in e])),'final_success_at_0p15rad':int(sum(a['final_success_at_0p15rad'] for a in e)),'ever_success_at_0p15rad':int(sum(a['ever_success_at_0p15rad'] for a in e)),'mean_native_transition_mse':float(np.mean([a['native_transition_mse'] for a in rr])),'mean_corrected_transition_mse':float(np.mean([a['corrected_transition_mse'] for a in rr]))}
 (R/'native_damping_summary.json').write_text(json.dumps(summary,indent=2));(R/'native_damping_episodes.json').write_text(json.dumps(episodes,indent=2));(R/'native_damping_rows.json').write_text(json.dumps(rows));np.savez_compressed(R/'native_damping_frames.npz',**frames)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
