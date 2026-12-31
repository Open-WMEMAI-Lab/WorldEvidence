import os
os.environ.setdefault('MUJOCO_GL','egl')
import json,pathlib,numpy as np,mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from base_native import model
from closed_loop import execute
R=pathlib.Path(__file__).resolve().parent;P=json.loads((R/'menu_protocol.json').read_text());z=np.load(R/'results/menu.npz');rng=np.random.default_rng(P['seed'])
mass=rng.uniform(.16,.24);fric=rng.uniform(.48,.72);t0=rng.uniform(.06,.10);t1=rng.uniform(.14,.22);t2=rng.uniform(.04,.09);init=[rng.uniform(-.04,.04),rng.uniform(-.012,.012),rng.uniform(-.025,.025)];cmds=rng.uniform([-2,-3],[5,3],size=(5,2));noise=rng.normal(0,1e-5,size=(161,2));offset=np.array([rng.choice([.035,.055,.075]),rng.choice([-.025,0,.025])])
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'pdf.fonttype':42})
fig,ax=plt.subplots(2,4,figsize=(8.4,3.4),layout='constrained')
for row,method in enumerate([0,2]):
 m=model(mass,fric,t0);d=mujoco.MjData(m);d.qpos[1:4]=init;mujoco.mj_forward(m,d);v=[d.qvel[:2].copy()+noise[0]];u=[];free=[]
 for k in range(40):execute(m,d,cmds[k//8],1,v,u,free,noise,rng,t0 if k<24 else t1)
 assert np.array_equal(d.qpos[2:4],z['trajectory_xy'][0,method,0])
 renderer=mujoco.Renderer(m,height=540,width=720)
 def frame(col):
  renderer.update_scene(d,camera='overview');rgb=renderer.render().copy();a=ax[row,col];a.imshow(rgb[125:415,85:655]);a.set_xticks([]);a.set_yticks([])
  for spine in a.spines.values():spine.set_visible(False)
  if row==0:a.set_title(f'{col*40*.004:.2f} s')
  if col==0:a.set_ylabel(['Constant menu','Diverse menu'][row])
 frame(0)
 for k,cmd in enumerate(z['actions'][0,method]):
  execute(m,d,cmd,20,v,u,free,noise,rng,t1 if k*20<60 else t2)
  assert np.array_equal(d.qpos[2:4],z['trajectory_xy'][0,method,k+1])
  if (k+1)%2==0:frame((k+1)//2)
 renderer.close()
fig.savefig(R/'figures/menu_native_frames.pdf',bbox_inches='tight',pad_inches=.05);fig.savefig(R/'figures/menu_native_frames.png',dpi=300,bbox_inches='tight',pad_inches=.05)
print('Exact measured context-0 trajectories reproduced at every replan; frames rendered.')
