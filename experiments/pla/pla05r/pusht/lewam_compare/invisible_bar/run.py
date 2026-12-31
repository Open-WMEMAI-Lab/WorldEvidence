import os,sys,pathlib,types,hashlib,json,time,importlib.util,numpy as np
os.environ.setdefault('SDL_VIDEODRIVER','dummy');os.environ.setdefault('SDL_AUDIODRIVER','dummy')
import torch
R=pathlib.Path(__file__).resolve().parents[2];D=R/'lewam_compare';A=R/'matched_pusht';SRC=D/'lewam-dd36038b8930ca439c2d3c7d4d92f81f1caf6c18';S=A/'stable_small';sys.path[:0]=[str(SRC),str(S)]
root=D/'spt/stable_pretraining'
for name,path in [('stable_pretraining',root),('stable_pretraining.backbone',root/'backbone')]:
 ns=types.ModuleType(name); ns.__path__=[str(path)];sys.modules[name]=ns
from lewam.models.lewam import build_model
import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.pusht');ns.__path__=[str(S/'stable_worldmodel/envs/pusht')];sys.modules[ns.__name__]=ns
from stable_worldmodel.envs.pusht.env import PushT
w=A/'pla05q_audit/upstream_snippets/ood_wrappers.py';sp=importlib.util.spec_from_file_location('preplay_ood',w);ood=importlib.util.module_from_spec(sp);sp.loader.exec_module(ood)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ck=D/'lewam_best.pt'; cfgfile=D/'lewam_config.json';assert sha(ck)=='e649a703b224e4144fa068b73ae6ab3735cf60b81ed2ffe36898c1e26474d5fb';assert sha(cfgfile)=='ce62d0964ec1a44ce8b0c5d6438e33f3e9c91c5050cc9595ea91d75a864e7efc';cfg=json.loads(cfgfile.read_text());cfg.setdefault('action_dim',cfg['fs']*cfg['action_raw_dim']);assert cfg['encoder_backbone']=='resnet18dp' and cfg['goal_type']=='sampled' and cfg['history_len']==2 and cfg['history_stride']==5 and cfg['fs']==5
q=A/'pla05q_audit/source/suites/pusht_2b_ood_invisible_bar_truepush.json';assert sha(q)=='6ace16a732ecf724134bdcacb0496a0d6d3367409ad48c61487fc590acaefd92';tasks=json.loads(q.read_text())['tasks'];assert len(tasks)==50
OUT=D/'invisible_bar';P={'source_commit':'dd36038b8930ca439c2d3c7d4d92f81f1caf6c18','checkpoint_revision':'d8e7039c6e3d8eaec320ba0d0122a5e9c9ce23c2','checkpoint_sha256':sha(ck),'source_archive_sha256':sha(D/'source.tar.gz'),'config_sha256':sha(cfgfile),'suite_sha256':sha(q),'cases':list(range(50)),'conditions':['nominal','source_invisible_bar'],'physical_calls':100,'goal_offset':25,'exec_actions':5,'flow_seed':42,'scope':'Author direct policy adapted into common native environment; no gradient or candidate search, checkpoint action stats. Same prior source start/goal/reset/success/budget; 100 controls not author 50. Full 50 source tasks, no per-case tuning; paired nominal and authentic invisible bar. Not a globally pristine held-out claim.'}
pf=OUT/'PROTOCOL.json'; text=json.dumps(P,indent=2)+'\n'
if pf.exists():assert pf.read_text()==text
else:pf.write_text(text)
(OUT/'PROTOCOL.sha256').write_text(sha(pf)+'\n')
torch.set_num_threads(2);torch.set_num_interop_threads(1);m=build_model(cfg);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True);m.eval().requires_grad_(False)
def frozen():
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
h=frozen();print('loaded',sum(x.numel() for x in m.parameters()),h,flush=True)
mu=torch.tensor(cfg['action_mean']);sd=torch.tensor(cfg['action_std']).clamp_min(1e-6)
M=torch.tensor(cfg['input_norm_mean'])[:,None,None];V=torch.tensor(cfg['input_norm_std'])[:,None,None]
def norm(rgb):return ((torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255-M)/V)[None]

results=OUT/'results';results.mkdir(exist_ok=True)
with torch.inference_mode():
 for i in P['cases']:
  t=tasks[i];goal=np.asarray(t['goal_state']);reference=None
  for blocked in [False,True]:
   path=results/f'{i:02}_{int(blocked)}.json'
   if path.exists():
    already=json.loads(path.read_text());reference=tuple(already['frame_pair']);continue
   raw=PushT(resolution=224);env=ood.OODPushTWrapper(raw)
   try:
    env.reset(seed=260625,options={'state':np.asarray(t['start_state'],float),'goal_state':goal})
    env.configure_ood(bar_center=t['bar_center'] if blocked else None,bar_normal=t['bar_normal'] if blocked else None,half_len=t['half_len'],half_thick=t['half_thick'],mass_mult=1.)
    start=raw._get_obs().copy();goal_rgb=raw._goal.copy();rgb=raw.render().copy();pair=(hashlib.sha256(rgb.tobytes()).hexdigest(),hashlib.sha256(goal_rgb.tobytes()).hexdigest())
    if reference is None:reference=pair
    else:assert reference==pair
    zg=m.encode(norm(goal_rgb));rng=torch.Generator(device='cpu').manual_seed(42);prev=None;steps_left=25/5;states=[start.tolist()];cmds=[];proposed=[];film=[rgb];clips=0;elapsed=0.;contacts=[];barriers=[]
    for k in range(20):
     tic=time.monotonic();z=m.encode(norm(rgb));hist=torch.zeros(1,2,m.z_dim);pad=torch.ones(1,2,dtype=torch.bool);hist[:,1]=z;pad[:,1]=False
     if prev is not None:hist[:,0]=prev;pad[:,0]=False
     hn=torch.tensor([min(max(steps_left,1.),cfg['H_max'])/cfg['H_max']],dtype=torch.float32);a=m.predict_actions(hist,pad,z_goal=zg,h_norm=hn,generator=rng);assert a.shape==(1,10,2) and torch.isfinite(a).all();raw_action=(a[0,:5]*sd+mu);clips+=int((raw_action.abs()>1).sum());act=raw_action.clamp(-1,1).numpy();proposed.append(raw_action.tolist());prev=z;steps_left=max(steps_left-1,1.);elapsed+=time.monotonic()-tic
     for x in act:
      old=env.ood_hits;env.step(x.astype(np.float32));barriers.append(env.ood_hits-old);cmds.append(x.tolist());states.append(raw._get_obs().copy().tolist());contacts.append(int(raw.n_contact_points))
     rgb=raw.render().copy();film.append(rgb)
    p=np.asarray(states);assert p.shape==(101,7) and len(cmds)==100 and np.isfinite(p).all();nv=[raw.eval_state(goal,s) for s in p];hit=np.flatnonzero([bool(x[0]) for x in nv]);pos=np.linalg.norm(p[:,:4]-goal[:4],axis=1);ang=np.abs((p[:,4]-goal[4]+np.pi)%(2*np.pi)-np.pi)
    row={'model':'LeWAM','case':i,'blocked':blocked,'actual_commands':100,'replans':20,'ode_steps':cfg['n_flow_steps'],'first_hit_command':int(hit[0]) if len(hit) else None,'terminal_success':bool(nv[-1][0]),'ever_success':bool(len(hit)),'sustained_final10':all(bool(x[0]) for x in nv[-10:]),'terminal_native_distance':float(nv[-1][1]),'terminal_joint_position_error_px':float(pos[-1]),'terminal_block_angle_error_rad':float(ang[-1]),'frame_pair':list(pair),'source_goal':goal.tolist(),'controls':cmds,'raw_unclipped_proposals':proposed,'states':states,'contacts':contacts,'barrier_hits':barriers,'clipped_values':clips,'planning_wall_seconds':elapsed,'frozen_hash':h};assert frozen()==h
    np.savez_compressed(path.with_suffix('.npz'),frames=np.stack(film+[goal_rgb]));tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row));tmp.replace(path);print(i,blocked,row['terminal_success'],row['terminal_joint_position_error_px'],sum(barriers),flush=True)
   finally:env.close()
