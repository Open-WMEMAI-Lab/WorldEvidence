from pathlib import Path
import json,numpy as np,gymnasium as gym,gym_pusht
P=Path(__file__).resolve().parent
paths=list((P/'diffusion_qualification').glob('*/*.npz'))+list((P/'vla_qualification').glob('*.npz'))
out={}
for p in paths:
 d=np.load(p);z=d['trace'];seed=int(p.stem.split('_')[0])
 e=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos',render_mode='rgb_array');o,i=e.reset(seed=seed);assert np.array_equal(np.r_[i['pos_agent'],i['block_pose']],d['initial']);records=[]
 for a in z[:,:2]:
  o,r,_,_,i=e.step(a);records.append(np.r_[i['pos_agent'],i['block_pose'],r,i['coverage'],int(i['is_success']),i['n_contacts']])
 err=float(np.max(np.abs(z[:,4:13]-np.asarray(records))));assert err<1e-8
 key=str(p.relative_to(P));out[key]={'steps':len(z),'max_error':err,'max_coverage':float(z[:,10].max()),'final_coverage':float(z[-1,10]),'physical_translation':float(np.linalg.norm(z[-1,6:8]-d['initial'][2:4]))};e.close()
(P/'qualification_verify.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
