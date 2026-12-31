"""Native SmolVLA checkpoint qualification with the published one-camera PushT contract."""
import os,json,time,hashlib,argparse
from pathlib import Path
import numpy as np,torch,gymnasium as gym,gym_pusht,pyarrow.parquet as pq
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
P=Path(__file__).resolve().parent
def main():
 a=argparse.ArgumentParser();a.add_argument('--device',choices=['cpu','cuda'],default='cpu');a.add_argument('--horizon',type=int,default=8);a.add_argument('--seed',type=int,default=11801);a.add_argument('--conditions',nargs='+',default=['nominal','contrast']);args=a.parse_args()
 torch.set_num_threads(3)
 if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 ck=P/'smolvla';cfg=PreTrainedConfig.from_pretrained(ck,device=args.device)
 assert cfg.vlm_model_name=='HuggingFaceTB/SmolVLM2-500M-Video-Instruct' and not cfg.load_vlm_weights
 cfg.vlm_model_name=str(P/'smolvlm_arch')
 assert cfg.empty_cameras==0 and tuple(cfg.input_features['observation.state'].shape)==(2,) and tuple(cfg.output_features['action'].shape)==(2,)
 m=SmolVLAPolicy.from_pretrained(ck,config=cfg,strict=True).to(args.device).eval()
 pre,post=make_pre_post_processors(cfg,pretrained_path=str(ck),preprocessor_overrides={'device_processor':{'device':args.device},'tokenizer_processor':{'tokenizer_name':str(ck/'tokenizer')}})
 task=str(pq.read_table(P/'tasks.parquet').to_pandas().index[0])
 print('native task',repr(task),'parameters',sum(x.numel() for x in m.parameters()),flush=True)
 out=P/'vla_qualification';out.mkdir(exist_ok=True)
 for condition in args.conditions:
  torch.manual_seed(args.seed);e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
  obs,info=e.reset(seed=args.seed);initial=np.r_[info['pos_agent'],info['block_pose']];m.reset();rows=[];start=time.perf_counter()
  with torch.inference_mode():
   for step in range(args.horizon):
    image=torch.from_numpy(obs['pixels']).permute(2,0,1).float()/255
    if condition=='contrast':image=image*.85
    sample={'observation.image':image,'observation.state':torch.tensor(obs['agent_pos']).float(),'task':task}
    action=post(m.select_action(pre(sample))).detach().cpu().squeeze(0).numpy()
    assert action.shape==(2,) and np.isfinite(action).all(),action
    applied=np.clip(action,0,512);obs,r,_,_,info=e.step(applied)
    rows.append(np.r_[applied,action,info['pos_agent'],info['block_pose'],r,info['coverage'],int(info['is_success']),info['n_contacts']])
  e.close();z=np.asarray(rows);np.savez_compressed(out/f'{args.seed}_{condition}.npz',trace=z,initial=initial)
  print(condition,'seconds',time.perf_counter()-start,'coverage',z[:,10].max(),flush=True)
 (out/'metadata.json').write_text(json.dumps({'model':'cl047/MySmolvlaModel','revision':'7ab86422a76c4a4df6f13210cee801e75c64bfdf','sha256':hashlib.file_digest((ck/'model.safetensors').open('rb'),'sha256').hexdigest(),'params':sum(x.numel() for x in m.parameters()),'task':task,'seed':args.seed,'horizon':args.horizon,'device':args.device},indent=2))
if __name__=='__main__':main()
