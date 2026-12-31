import json,time,hashlib,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import mujoco
H=Path(__file__).resolve().parent;P=json.loads((H/'protocol.json').read_text());S=P['simulation'];G=P['geometry'];F=P['factors']
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_lock(f):
 for l in (H/f).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert digest(H/p)==h,p
def seeds(split):
 a,b=P['seeds'][split];return range(a,b+1)
def menu(split):return np.linspace(-.06,.30,181 if split=='test' else (145 if split=='development' else 41))
def config(split,seed):
 rng=np.random.default_rng(seed);idx=seed-P['seeds'][split][0];ood=split=='test' and idx%2==1
 geom=np.array([rng.uniform(*G['mass_kg']),rng.uniform(*G['half_x_m']),rng.uniform(*G['half_y_m']),rng.uniform(*(G['com_x_ood_m'] if ood else G['com_x_train_m']))])
 levels=np.array([[rng.uniform(*l) for l in F[k]] for k in ['translation_damping_Ns_m','rotation_damping_Nms_rad']])
 fac=np.array([[levels[0,c>>1],levels[1,c&1]] for c in range(4)])
 return geom,levels,fac,ood
def model(g,dx,dr):
 m,hx,hy,r=g
 xml=f'<mujoco model="we_pla04c"><compiler angle="radian"/><option timestep="{S["dt"]}" gravity="0 0 0" integrator="implicitfast"/><worldbody><body name="obj"><joint name="x" type="slide" axis="1 0 0" damping="{dx}"/><joint name="theta" type="hinge" axis="0 0 1" damping="{dr}"/><geom name="body" type="box" size="{hx} {hy} {G["half_z_m"]}" pos="{r} 0 0" mass="{m}"/></body></worldbody><actuator><motor joint="x" ctrllimited="true" ctrlrange="-2 2"/><motor joint="theta" ctrllimited="true" ctrlrange="-.35 .35"/></actuator></mujoco>'
 return mujoco.MjModel.from_xml_string(xml)
def init(m,d,theta):
 mujoco.mj_resetData(m,d);d.qpos[1]=theta;mujoco.mj_forward(m,d)
def rollout(m,action,record=True):
 f,t,theta=action;d=mujoco.MjData(m);init(m,d,theta)
 if not record:
  d.ctrl[:]=[f,t];mujoco.mj_step(m,d,nstep=S['active_steps']);d.ctrl[:]=0;mujoco.mj_step(m,d,nstep=S['steps']-S['active_steps']);return d.qpos.copy()-[0,theta]
 q=np.empty((S['steps']+1,2,2));q[0,0]=d.qpos;q[0,1]=d.qvel;work=np.empty((S['steps'],2))
 for i in range(S['steps']):
  d.ctrl[:]=[f,t] if i<S['active_steps'] else 0
  v=d.qvel.copy();mujoco.mj_step(m,d)
  q[i+1,0]=d.qpos;q[i+1,1]=d.qvel
  work[i]=abs(d.ctrl*(v+d.qvel)*.5)*S['dt']
 assert np.isfinite(q).all()
 return q,work
def actions(split):
 return np.vstack([S['fresh_probe'],S['angular_probe'],np.c_[np.full(len(menu(split)),S['query_force_N']),menu(split),np.full(len(menu(split)),S['query_start_angle_rad'])]])
def build(job):
 split,seed=job;path=H/'data'/split/f'{seed}.npz'
 if path.exists():return seed,'exists'
 g,lev,fac,ood=config(split,seed);a=actions(split);Q=[];W=[];receipts=[];mat=[]
 for dx,dr in fac:
  m=model(g,dx,dr);d=mujoco.MjData(m);init(m,d,S['query_start_angle_rad']);mm=np.empty((2,2));mujoco.mj_fullM(m,mm,d.qM);mat.append(mm)
  rec=np.r_[m.body_mass[1],m.body_ipos[1],m.body_inertia[1],m.dof_damping,m.geom_size[0]];receipts.append(rec)
  qw=[rollout(m,v) for v in a];Q.append(np.stack([z[0] for z in qw]));W.append(np.stack([z[1] for z in qw]))
 Q=np.stack(Q);W=np.stack(W);out=dict(seed=seed,split=split,geom=g,levels=lev,factors=fac,ood=ood,actions=a,q=Q,work=W,receipts=np.stack(receipts),mass_matrix=np.stack(mat))
 tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**out)
 tmp.replace(path);return seed,'generated'
def load(split):
 for s in seeds(split):
  with np.load(H/'data'/split/f'{s}.npz',allow_pickle=False) as z:yield {k:z[k] for k in z.files}
def main():
 p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=['train','development','test']);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
 verify_lock('protocol_simulation.sha256');assert mujoco.__version__==S['mujoco_version']
 if a.split=='test':verify_lock('fit_receipt.sha256');verify_lock('analysis_code.sha256')
 (H/'data'/a.split).mkdir(parents=True,exist_ok=True);t=time.perf_counter()
 with ProcessPoolExecutor(max_workers=a.workers) as e:
  for i,r in enumerate(e.map(build,[(a.split,s) for s in seeds(a.split)])):
   if (i+1)%8==0 or i+1==len(seeds(a.split)):print(a.split,i+1,r,flush=True)
 print('seconds',time.perf_counter()-t)
if __name__=='__main__':main()
