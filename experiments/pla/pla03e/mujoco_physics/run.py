"""Qualify force-controlled pusher trajectories in MuJoCo."""
from pathlib import Path
import argparse,itertools,json
import numpy as np
import mujoco
HERE=Path(__file__).parent;P=json.loads((HERE/'protocol.json').read_text())
XML="""<mujoco model="pla03e_finite_mass_push"><compiler angle="radian"/>
<option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
<worldbody>
<geom name="floor" type="plane" size="2 2 .1" friction=".1 .005 .0001"/>
<body name="pusher" pos="0 0 .045"><joint name="px" type="slide" axis="1 0 0" damping="2"/><joint name="py" type="slide" axis="0 1 0" damping="2"/><geom name="pusher_geom" type="sphere" size=".035" mass=".4" friction=".9 .005 .0001"/></body>
<body name="block" pos="0 0 .04"><freejoint name="free"/><geom name="block_geom" type="box" size=".065 .05 .04" mass="{mass}" priority="1" friction="{friction} .005 .0001" condim="3"/></body>
</worldbody><actuator><motor name="mx" joint="px" gear="1" ctrllimited="true" ctrlrange="-5 5"/><motor name="my" joint="py" gear="1" ctrllimited="true" ctrlrange="-5 5"/></actuator></mujoco>"""
def simulation(model,init,act):
    d=mujoco.MjData(model);d.qpos[:2]=init[:2];d.qpos[2:5]=[init[2],init[3],.04]
    theta=init[4];d.qpos[5:9]=[np.cos(theta/2),0,0,np.sin(theta/2)]
    mujoco.mj_forward(model,d)
    b=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'block');g1=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'pusher_geom');g2=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'block_geom')
    q=[d.qpos.copy()];v=[d.qvel.copy()];xy=[d.xpos[b].copy()];ct=[]
    for a in act:
      d.ctrl[:]=a;mujoco.mj_step(model,d)
      q.append(d.qpos.copy());v.append(d.qvel.copy());xy.append(d.xpos[b].copy())
      ct.append(sum({c.geom1,c.geom2}=={g1,g2} for c in d.contact[:d.ncon]))
    return np.array(q),np.array(v),np.array(xy),np.array(ct)
def build(seed):
    rng=np.random.default_rng(seed);ranges=P['factor_ranges'];levels=[[rng.uniform(*ranges[k+'_low']),rng.uniform(*ranges[k+'_high'])] for k in ['mass','friction','damping']]
    factors=np.array([[levels[i][bit] for i,bit in enumerate(bits)] for bits in itertools.product([0,1],repeat=3)])
    bx,by=rng.uniform(-.015,.015,2);init=np.array([bx-.14,by+rng.uniform(-.018,.018),bx,by,rng.uniform(-.2,.2)])
    qx,qy=rng.uniform(-.015,.015,2);qinit=np.array([qx-.145,qy+rng.uniform(-.025,.025),qx,qy,rng.uniform(-.25,.25)])
    amp=rng.uniform(1.7,2.3);l=rng.uniform(.25,.5)
    s0=np.array([[amp,0],[amp,l],[.8,-l],[0,0]])
    supports=np.stack([np.repeat(s0,40,axis=0),np.repeat(s0[[0,2,1,3]],40,axis=0)])
    queries=np.stack([np.repeat(np.array([[a,sgn*.16*a],[a,sgn*.16*a],[a,sgn*.16*a],[0,0]]),40,axis=0) for a in [1.4,2.6] for sgn in [-1,1]])
    s=[];q=[];receipts=[]
    for mass,fric,damp in factors:
      m=mujoco.MjModel.from_xml_string(XML.format(mass=mass,friction=fric))
      ji=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,'free');adr=m.jnt_dofadr[ji];m.dof_damping[adr:adr+6]=damp
      body=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'block');geom=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'block_geom')
      receipts.append([m.body_mass[body],m.geom_friction[geom,0],m.dof_damping[adr]])
      s.append([simulation(m,init,a) for a in supports]);q.append([simulation(m,qinit,a) for a in queries])
    out={k:np.stack([np.stack([x[i] for x in rr]) for rr in z]) for z,prefix in [(s,'support'),(q,'query')] for i,k in enumerate([prefix+'_qpos',prefix+'_qvel',prefix+'_xyz',prefix+'_contacts'])}
    np.testing.assert_allclose(receipts,factors,atol=1e-12)
    for prefix in ['support','query']:
      k=out[prefix+'_qpos'][:,:,0];np.testing.assert_array_equal(k,np.broadcast_to(k[0,0],k.shape))
    out.update(factors=factors,physics_receipts=np.array(receipts),support_init=init,query_init=qinit,support_action=supports,query_action=queries,seed=seed)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['development','test'],required=True);a=p.parse_args()
    assert mujoco.__version__==P['mujoco_version']
    (HERE/'data').mkdir(exist_ok=True)
    rows=[]
    for i in P[a.split+'_seeds']:
      z=build(i);np.savez_compressed(HERE/'data'/f'{i}.npz',**z)
      q=z['query_xyz'][:,:,-1,:2];s=z['support_xyz'][:,:,-1,:2];row={'seed':i,'support_action_shift_m':float(np.linalg.norm(s[:,0]-s[:,1],axis=-1).mean()),'query_contact_fraction':float((z['query_contacts'].sum(-1)>0).mean()),'support_contact_fraction':float((z['support_contacts'].sum(-1)>0).mean())}
      for name,bit in [('mass',4),('friction',2),('damping',1)]:
        row[name+'_endpoint_shift_m']=float(np.mean([np.linalg.norm(q[r]-q[r^bit],axis=-1).mean() for r in range(8) if not r&bit]))
      rows.append(row);print(row,flush=True)
    (HERE/f'{a.split}_results.json').write_text(json.dumps(rows,indent=2)+'\n')
    print({k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='seed'})
if __name__=='__main__':main()
