import numpy as np, torch, json, time, gymnasium as gym, gym_pusht
from pathlib import Path
from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
P=Path(__file__).resolve().parent
torch.set_num_threads(2)
cfg=PreTrainedConfig.from_pretrained(P/'vqbet',device='cpu')
p=VQBeTPolicy.from_pretrained(P/'vqbet',config=cfg,strict=True).eval()
pre,post=make_pre_post_processors(cfg,pretrained_path=str(P/'vqbet'),preprocessor_overrides={'device_processor':{'device':'cpu'}})
out=P/'vq_extension'; out.mkdir(exist_ok=True)
summ=[]
for seed in range(10101,10117):
 for condition in ('nominal','contrast','contrast_known_inverse','contact_friction','weak_actuator'):
  torch.manual_seed(seed)
  env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
  o,info=env.reset(seed=seed);start=np.r_[info['pos_agent'],info['block_pose']]; p.reset()
  phys0=[env.unwrapped.block.mass,env.unwrapped.block.moment]
  if condition=='contact_friction':
   for shape in list(env.unwrapped.block.shapes)+list(env.unwrapped.agent.shapes):shape.friction=.7
  if condition=='weak_actuator':env.unwrapped.k_p*=.5
  phys1=[env.unwrapped.block.mass,env.unwrapped.block.moment]
  rows=[];t0=time.perf_counter()
  with torch.inference_mode():
   for i in range(200):
    pixels=o['pixels']
    if condition=='brightness':pixels=np.clip(pixels.astype(np.int16)+15,0,255).astype(np.uint8)
    if condition=='pause' and 40<=i<60:
     a=np.asarray(o['agent_pos']).copy()
    else:
     if condition=='pause' and i==60:p.reset()
     image=torch.tensor(pixels).permute(2,0,1).float()/255
     if condition in ('contrast','contrast_known_inverse'):image=image*.85
     if condition=='contrast_known_inverse':image=image/.85
     batch={'observation.image':image,'observation.state':torch.tensor(o['agent_pos']).float()}
     a=post(p.select_action(pre(batch))).squeeze(0).numpy()
    raw=np.asarray(a).copy(); a=np.clip(raw,0,512)
    o,r,t,tr,info=env.step(a)
    rows.append(np.r_[a,raw,info['pos_agent'],info['block_pose'],r,info['coverage'],float(info['is_success']),info['n_contacts']])
    if t or tr:break
  z=np.stack(rows)
  res=dict(seed=seed,condition=condition,steps=len(z),elapsed_s=time.perf_counter()-t0,success=bool(z[:,11].max()),max_reward=float(z[:,9].max()),max_coverage=float(z[:,10].max()),final_coverage=float(z[-1,10]),clipped_actions=int(np.any(z[:,:2]!=z[:,2:4],axis=1).sum()),mass_moment_before=phys0,mass_moment_after=phys1)
  np.savez_compressed(out/f'{seed}_{condition}.npz',trace=z,initial=start); summ.append(res);print(res,flush=True);env.close()
(out/'summary.json').write_text(json.dumps(summ,indent=2))
