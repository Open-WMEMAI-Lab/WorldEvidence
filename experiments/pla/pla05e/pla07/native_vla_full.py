from native_vla import *
import sys
PRO=json.loads((P/'vla_full_protocol.json').read_text())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--threads',type=int,default=3);a=ap.parse_args()
 torch.set_num_threads(a.threads)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 ck=P/'smolvla';cfg=PreTrainedConfig.from_pretrained(ck,device=a.device)
 assert cfg.vlm_model_name=='HuggingFaceTB/SmolVLM2-500M-Video-Instruct' and not cfg.load_vlm_weights
 cfg.vlm_model_name=str(P/'smolvlm_arch')
 assert cfg.empty_cameras==0 and tuple(cfg.input_features['observation.state'].shape)==(2,) and tuple(cfg.output_features['action'].shape)==(2,)
 m=SmolVLAPolicy.from_pretrained(ck,config=cfg,strict=True).to(a.device).eval()
 pre,post=make_pre_post_processors(cfg,pretrained_path=str(ck),preprocessor_overrides={'device_processor':{'device':a.device},'tokenizer_processor':{'tokenizer_name':str(ck/'tokenizer')}})
 task=str(pq.read_table(P/'tasks.parquet').to_pandas().index[0]);out=P/'vla_full';out.mkdir(exist_ok=True)
 for seed in a.seeds:
  for c in PRO['conditions']:
   torch.manual_seed(seed);e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array')
   ob,info=e.reset(seed=seed);init=np.r_[info['pos_agent'],info['block_pose']];m.reset();rows=[];start=time.perf_counter();kp0=e.unwrapped.k_p
   with torch.inference_mode():
    for step in range(200):
     phase=0 if step<40 else 1 if step<100 else 2 if step<160 else 3
     e.unwrapped.k_p=kp0*([1,.5,1,.75][phase] if c=='switch' else 1)
     im=torch.from_numpy(ob['pixels']).permute(2,0,1).float()/255
     if c=='contrast':im=im*.85
     batch={'observation.image':im,'observation.state':torch.tensor(ob['agent_pos']).float(),'task':task}
     raw=post(m.select_action(pre(batch))).detach().cpu().squeeze(0).numpy();assert raw.shape==(2,) and np.isfinite(raw).all()
     cmd=np.clip(raw,0,512)
     if c=='hold' and 54<=step<62:cmd=ob['agent_pos'].copy()
     ob,r,_,_,info=e.step(cmd);rows.append(np.r_[cmd,raw,info['pos_agent'],info['block_pose'],r,info['coverage'],int(info['is_success']),info['n_contacts'],e.unwrapped.k_p/kp0])
   e.close();z=np.asarray(rows);p=out/f'{seed}_{c}.npz';assert not p.exists();np.savez_compressed(p,trace=z,initial=init)
   print(seed,c,'seconds',time.perf_counter()-start,'max',z[:,10].max(),'final',z[-1,10],'ever',bool(z[:,11].max()),flush=True)
if __name__=='__main__':main()
