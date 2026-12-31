"""Simulate rail-constrained contact dynamics in two physical lanes using MuJoCo."""
import os,json,hashlib,argparse,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
H=Path(__file__).resolve().parent
P=json.loads((H/'protocol.json').read_text())
S=P['simulation']; G=P['geometry']; F=P['factors']
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_hash(f):
 for l in (H/f).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert digest(H/p)==h,p
def seeds(split):
 a,b=P['seeds'][split];return range(a,b+1)
def forces(split):
 return np.r_[S['support_forces_N'],S['train_query_forces_N'] if split!='test' else np.r_[0,.0125+.025*np.arange(80),2.]]
def config(split,seed):
 rng=np.random.default_rng(seed); idx=seed-P['seeds'][split][0];ood=split=='test' and idx%2==1
 hx=rng.uniform(*(G['test_ood_half_x'] if ood else G['training_half_x']),size=2)
 gap=rng.uniform(*G['gap_m'],size=2)
 levels=np.array([[[rng.uniform(*z) for z in fac] for fac in F['ranges']] for _ in range(2)])
 allowed=np.array([0,1,2,5,6,7]);bits=np.array(F['code_bits'])
 old=rng.choice(allowed,2) if split!='test' else np.array([idx%8,(idx//8+idx)%8])
 flips=np.array([rng.choice([b for b in bits if split=='test' or (c^b) in allowed]) for c in old])
 new=old^flips
 codes=np.array([old,[new[0],old[1]],[old[0],new[1]],new]) if split!='train' else old[None]
 factors=np.array([[levels[l,np.arange(3),((c&bits)!=0).astype(int)] for l,c in enumerate(row)] for row in codes])
 return hx,gap,ood,levels,codes,flips,factors
def model(hx,gap,factors):
 bodies=[]; actuators=[]
 for i,(x,g,(m,d,k)) in enumerate(zip(hx,gap,factors)):
  y=G['lane_y'][i]
  bodies.append(f'<body name="p{i}" pos="{-x-G["pusher_radius_m"]-g} {y} .04"><joint name="pj{i}" type="slide" axis="1 0 0" damping="{G["pusher_damping"]}"/><geom name="pg{i}" type="sphere" size="{G["pusher_radius_m"]}" mass="{G["pusher_mass_kg"]}" friction=".1 .005 .0001"/></body>')
  bodies.append(f'<body name="b{i}" pos="0 {y} .04"><joint name="bj{i}" type="slide" axis="1 0 0" damping="{d}" stiffness="{k}" springref="0"/><geom name="bg{i}" type="box" size="{x} {G["half_y"]} {G["half_z"]}" mass="{m}" friction=".1 .005 .0001"/></body>')
  actuators.append(f'<motor name="a{i}" joint="pj{i}" gear="1" ctrllimited="true" ctrlrange="0 {S["force_limit_N"]}"/>')
 xml='<mujoco model="we_pla04b"><compiler angle="radian"/><option timestep=".005" gravity="0 0 0" integrator="implicitfast" solver="Newton" iterations="100" tolerance="1e-12"><flag warmstart="disable"/></option><worldbody>'+''.join(bodies)+'</worldbody><actuator>'+''.join(actuators)+'</actuator></mujoco>'
 return mujoco.MjModel.from_xml_string(xml)
def sim(m,a):
 d=mujoco.MjData(m);mujoco.mj_forward(m,d)
 pos=np.empty((161,2,2),np.float32);vel=np.empty_like(pos);work=np.empty((160,2),np.float32);contact=np.zeros((160,2),np.int8)
 ids=[{m.geom(f'pg{i}').id,m.geom(f'bg{i}').id} for i in range(2)]
 pos[0]=d.qpos.reshape(2,2); vel[0]=d.qvel.reshape(2,2)
 for t in range(160):
  f=a if t<S['force_steps'] else 0.
  d.ctrl[:]=f;v=d.qvel[::2].copy();mujoco.mj_step(m,d)
  pos[t+1]=d.qpos.reshape(2,2);vel[t+1]=d.qvel.reshape(2,2)
  work[t]=abs(f*(v+d.qvel[::2])*.5)*S['timestep_s']
  for c in d.contact[:d.ncon]:
   pair={c.geom1,c.geom2}
   for i in range(2):contact[t,i]+=pair==ids[i]
 assert np.isfinite(pos).all() and np.isfinite(vel).all()
 return pos,vel,contact,work
def build(job):
 split,seed=job;path=H/'data'/split/f'{seed}.npz'
 if path.exists():return seed,'existing'
 hx,gap,ood,levels,codes,flips,factors=config(split,seed);fs=forces(split);tr=[];receipts=[]
 for fac in factors:
  m=model(hx,gap,fac)
  rec=[]
  for l in range(2):
   j=m.joint(f'bj{l}').id;b=m.body(f'b{l}').id
   rec.append([m.body_mass[b],m.dof_damping[m.jnt_dofadr[j]],m.jnt_stiffness[j],m.geom(f'bg{l}').size[0],m.body_mass[m.body(f'p{l}').id]])
  receipts.append(rec);tr.append([sim(m,a) for a in fs])
 out=dict(seed=seed,split=split,hx=hx,gap=gap,ood=ood,levels=levels,codes=codes,flips=flips,factors=factors,receipts=np.array(receipts),forces=fs)
 for i,k in enumerate(['qpos','qvel','contact','abs_work_j']):out[k]=np.stack([np.stack([x[i] for x in r]) for r in tr])
 np.testing.assert_allclose(out['receipts'][...,:3],factors,atol=1e-12)
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**out)
 tmp.replace(path);return seed,'generated'
def load(split):
 for seed in seeds(split):
  with np.load(H/'data'/split/f'{seed}.npz',allow_pickle=False) as z:yield {k:z[k] for k in z.files}
def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['train','development','test'],required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 verify_hash('protocol_and_simulation.sha256')
 assert mujoco.__version__==S['version']
 if a.split=='test':verify_hash('fit_receipt.sha256');verify_hash('analysis_code.sha256')
 (H/'data'/a.split).mkdir(parents=True,exist_ok=True)
 t=time.perf_counter()
 with ProcessPoolExecutor(max_workers=a.workers) as e:
  for i,r in enumerate(e.map(build,[(a.split,s) for s in seeds(a.split)])):
   if (i+1)%8==0 or i+1==len(seeds(a.split)):print(a.split,i+1,r,flush=True)
 print('seconds',time.perf_counter()-t)
if __name__=='__main__':main()
