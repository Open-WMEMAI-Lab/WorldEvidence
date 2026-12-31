"""Replay the prespecified context 0 for visualization."""
import os, pathlib,sys,json,hashlib,numpy as np,mujoco
os.environ.setdefault('MUJOCO_GL','egl')
R=pathlib.Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
sys.path.insert(0,str(R.parent/'repro_ijk/WorldEvidence_PLA05IJK/pla05j'))
from base_native import model
from closed_loop import execute
z=np.load(R/'results/trajectories.npz');rng=np.random.default_rng(P['seed'])
mass=rng.uniform(.16,.24);fric=rng.uniform(.48,.72)
a=rng.uniform(.05,.09);b=rng.uniform(.18,.26);c=rng.uniform(.04,.09)
init=[rng.uniform(-.02,.02),rng.uniform(-.008,.008),rng.uniform(-.012,.012)]
cmds=rng.uniform([-3,-2],[1,2],size=(15,2));noise=rng.normal(0,1e-5,(481,2))
delta=rng.choice([-.012,0.,.012]);off=np.array([[.025,0],[.050,delta],[.075,0]])
assert np.array_equal(np.array([mass,fric,a,b,c]),z['params'][0])
ims=[]
for j,n in enumerate(P['methods']):
 m=model(mass,fric,a);d=mujoco.MjData(m);d.qpos[1:4]=init;mujoco.mj_forward(m,d);v=[d.qvel[:2].copy()+noise[0]];u=[];free=[]
 for k in range(120):execute(m,d,cmds[k//8],1,v,u,free,noise,rng,a)
 assert np.array_equal(d.qpos[2:4],z['trajectory_xy'][0,j,0])
 assert np.array_equal(d.qpos[2:4]+off,z['goals'][0])
 renderer=mujoco.Renderer(m,height=540,width=720);row=[]
 def frame():
  renderer.update_scene(d,camera='overview');row.append(renderer.render().copy()[125:415,85:655])
 frame()
 for k,command in enumerate(z['controls'][0,j]):
  execute(m,d,command,20,v,u,free,noise,rng,b if k<12 else c)
  assert np.array_equal(d.qpos[2:4],z['trajectory_xy'][0,j,k+1])
  if (k+1)%6==0:frame()
 renderer.close();ims.append(row)
np.savez_compressed(R/'results/native_frames.npz',images=np.array(ims))
(R/'results/render_receipt.json').write_text(json.dumps({'context':0,'every_replan_matches':True,'steps':[0,120,240,360],'sha256':hashlib.sha256((R/'results/native_frames.npz').read_bytes()).hexdigest()},indent=2))
