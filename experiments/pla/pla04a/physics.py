"""Collect unfiltered MuJoCo force-controlled trajectories."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import mujoco
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent; P=json.loads((H/'protocol.json').read_text())
XML="""<mujoco model="pla04a_force_push">
<compiler angle="radian"/><option timestep=".005" gravity="0 0 -9.81" integrator="implicitfast"/>
<worldbody><geom name="floor" type="plane" size="2 2 .1" friction=".1 .005 .0001"/>
<body name="pusher" pos="0 0 .045"><joint name="px" type="slide" axis="1 0 0" damping="2"/><joint name="py" type="slide" axis="0 1 0" damping="2"/><geom name="pusher_geom" type="sphere" size=".035" mass=".4" friction=".9 .005 .0001"/></body>
<body name="block" pos="0 0 .04"><freejoint name="free"/><geom name="block_geom" type="box" size="{hx} {hy} .04" mass="{mass}" priority="1" friction="{fric} .005 .0001" condim="3"/></body></worldbody>
<actuator><motor name="mx" joint="px" gear="1" ctrllimited="true" ctrlrange="-5 5"/><motor name="my" joint="py" gear="1" ctrllimited="true" ctrlrange="-5 5"/></actuator></mujoco>"""
def digest(f):
 with open(f,'rb') as q:return hashlib.file_digest(q,'sha256').hexdigest()
def verify_lock():
 assert digest(H/'protocol.json')==(H/'protocol_frozen.sha256').read_text().split()[0]
 assert mujoco.__version__=='3.3.7'
def get_seeds(split):
 lo,hi=P['seeds'][split];return list(range(lo,hi+1))
def actions(split):
 base=np.array([[2.2,0],[2.2,.65],[-.8,-.65],[0,0]],dtype=np.float64)
 support=base[np.array(P['support_permutations'])]
 amps=[1.55,2.2,2.85] if split=='test' else [1.35,1.9,2.6]; factor=.22 if split=='test' else .16
 query=np.array([[[a,s*factor*a]]*3+[[0,0]] for a in amps for s in [-1,1]])
 assert all(sorted(map(tuple,x))==sorted(map(tuple,support[0])) for x in support)
 return support,query
def sim(m,init,chunks):
 d=mujoco.MjData(m);d.qpos[:2]=init[:2];d.qpos[2:5]=[init[2],init[3],.04]
 t=init[4];d.qpos[5:9]=[np.cos(t/2),0,0,np.sin(t/2)]
 mujoco.mj_forward(m,d)
 pid=m.geom('pusher_geom').id;bid=m.geom('block_geom').id
 pos=np.empty((161,9),np.float32);vel=np.empty((161,8),np.float32);contact=np.empty(160,np.int8);work=np.empty(160,np.float32)
 pos[0]=d.qpos;vel[0]=d.qvel
 for k in range(160):
  a=chunks[k//40];d.ctrl[:]=a;v0=d.qvel[:2].copy();mujoco.mj_step(m,d)
  pos[k+1]=d.qpos;vel[k+1]=d.qvel
  contact[k]=sum((c.geom1==pid and c.geom2==bid) or (c.geom2==pid and c.geom1==bid) for c in d.contact[:d.ncon])
  work[k]=np.sum(np.abs(a*(v0+d.qvel[:2])*.5))*.005
 assert np.isfinite(pos).all() and np.isfinite(vel).all()
 return pos,vel,contact,work
def build(job):
 split,seed=job; dest=H/'data'/split/f'{seed}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():
  with np.load(dest,allow_pickle=False) as z:assert int(z['seed'])==seed and str(z['split'])==split
  return seed,'existing'
 rng=np.random.default_rng(seed); idx=seed-P['seeds'][split][0]
 geom_ood=split=='test' and idx%2==1
 hx=rng.uniform(*([.073,.083] if geom_ood else [.055,.065])); hy=rng.uniform(*([.033,.041] if geom_ood else [.045,.055]))
 levels=np.array([[rng.uniform(*x) for x in P['factor_ranges'][k]] for k in ['mass','friction','damping']])
 codes=np.arange(8) if split=='test' else np.array([0,1,2,5,6,7])
 factors=np.array([[levels[j,(code>>b)&1] for j,b in enumerate([2,1,0])] for code in codes])
 def reset(gap,jitter):
  x,y=rng.uniform(-.015,.015,2)
  return np.array([x-hx-.035-gap,y+rng.uniform(-jitter,jitter),x,y,rng.uniform(-.25,.25)])
 si=reset(.04,.017); qi=reset(.045,.023)
 sup,query=actions(split); out={'seed':seed,'split':split,'codes':codes,'factors':factors,'geometry':np.array([hx,hy,.04]),'geometry_ood':geom_ood,'support_init':si,'query_init':qi,'support_action':sup,'query_action':query}
 receipts=[];all_s=[];all_q=[]
 for mass,fric,damp in factors:
  m=mujoco.MjModel.from_xml_string(XML.format(hx=hx,hy=hy,mass=mass,fric=fric))
  j=m.joint('free').id;adr=m.jnt_dofadr[j];m.dof_damping[adr:adr+6]=damp
  body=m.body('block').id;geom=m.geom('block_geom').id
  receipts.append(np.r_[m.body_mass[body],m.geom_friction[geom,0],m.dof_damping[adr:adr+6],m.body_inertia[body],m.geom_size[geom]])
  all_s.append([sim(m,si,a) for a in sup]);all_q.append([sim(m,qi,a) for a in query])
 out['receipts']=np.asarray(receipts)
 np.testing.assert_allclose(out['receipts'][:,:2],factors[:,:2],atol=1e-12)
 np.testing.assert_allclose(out['receipts'][:,2:8],np.broadcast_to(factors[:,2,None],(len(codes),6)))
 np.testing.assert_allclose(out['receipts'][:,11:],np.broadcast_to(out['geometry'],(len(codes),3)))
 for name,v in [('support',all_s),('query',all_q)]:
  for j,k in enumerate(['qpos','qvel','contact','abs_work_j']):out[name+'_'+k]=np.stack([np.stack([x[j] for x in r]) for r in v])
  t=out[name+'_qpos'][:,:,0];assert np.array_equal(t,np.broadcast_to(t[0,0],t.shape))
 tmp=dest.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**out)
 tmp.replace(dest);return seed,'generated'
def main():
 p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=['train','development','test']);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 verify_lock()
 if a.split=='test':
  for f in ['selection.json','training_receipt.json']:
   assert (H/f).exists()
   assert digest(H/f)==(H/(f+'.sha256')).read_text().split()[0],f
 start=time.time()
 with ProcessPoolExecutor(max_workers=a.workers) as e:
  for seed,stat in e.map(build,[(a.split,s) for s in get_seeds(a.split)]):print(a.split,seed,stat,flush=True)
 print('SECONDS',time.time()-start)
if __name__=='__main__':main()
