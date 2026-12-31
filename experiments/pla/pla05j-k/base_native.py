"""Reproduce paired actuator-state interventions in native simulation."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse,json,hashlib,pathlib
import numpy as np
import mujoco
R=pathlib.Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
A=np.array([[5.,0.],[5.,2.5],[5.,-2.5],[2.,0.],[0.,0.]])
H=np.array([20,60,120])
OFF=np.array([[x,y] for x in [.015,.035,.055] for y in [-.025,0.,.025]])
MODES=['source','zero','last_control','restore']
STATE=mujoco.mjtState.mjSTATE_INTEGRATION
XML='''<mujoco model="actuator-state-push">
<option timestep=".004" gravity="0 0 -9.81" integrator="implicitfast"/>
<visual><global offwidth="960" offheight="720"/><quality shadowsize="2048"/></visual>
<worldbody><light pos="0 -0.6 1.2" dir="0 .5 -1" diffuse=".9 .9 .9"/>
<camera name="overview" pos=".12 -.62 .65" xyaxes="1 0 0 0 .72 .7"/>
<geom name="table" type="plane" size="1 1 .02" rgba=".89 .91 .93 1" friction="1 .005 .0001"/>
<body name="pusher" pos="-0.15 0 .035"><joint name="px" type="slide" axis="1 0 0" damping="4"/>
<joint name="py" type="slide" axis="0 1 0" damping="4"/><geom type="cylinder" size=".025 .033" mass=".40" rgba=".20 .39 .56 1"/></body>
<body name="block" pos="0 0 .027"><freejoint/><geom name="object" type="box" size=".045 .037 .025" mass=".12" rgba=".78 .51 .26 1" friction=".35 .005 .0001"/></body>
</worldbody><actuator><general name="mx" joint="px" dyntype="filterexact" dynprm=".1" gainprm="1" ctrllimited="true" ctrlrange="-6 6"/>
<general name="my" joint="py" dyntype="filterexact" dynprm=".1" gainprm="1" ctrllimited="true" ctrlrange="-6 6"/></actuator></mujoco>'''
def model(mass,friction,tau):
    # Set physical values via XML before compiling derived inertias.
    return mujoco.MjModel.from_xml_string(XML.replace('mass=".12"',f'mass="{mass:.12g}"').replace('friction=".35 .005 .0001"',f'friction="{friction:.12g} .005 .0001"').replace('dynprm=".1"',f'dynprm="{tau:.12g}"'))
def get(m,d):
    s=np.empty(mujoco.mj_stateSize(m,STATE));mujoco.mj_getState(m,d,s,STATE);return s
def set_(m,d,s):
    mujoco.mj_setState(m,d,s,STATE);mujoco.mj_forward(m,d)
def trace(m,d,s,mode,a,frames=False):
    set_(m,d,s); true_act=d.act.copy()
    if mode in ('zero','restore'):d.act[:]=0
    if mode=='last_control':d.act[:]=d.ctrl
    if mode=='restore':d.act[:]=true_act
    mujoco.mj_forward(m,d)
    positions=[d.qpos.copy()]; states=[get(m,d)]
    assert np.isfinite(positions[0]).all()
    for _ in range(int(H[-1])):
        d.ctrl[:]=a;mujoco.mj_step(m,d)
        positions.append(d.qpos.copy())
        if frames:states.append(get(m,d))
    return np.array(positions),np.array(states)
def main():
    all_out={}
    for split,cfg in P['cohorts'].items():
        rng=np.random.default_rng(cfg['seed']);results=[];parents=[];pars=[];controls=[];acts=[]
        for i in range(cfg['contexts']):
            param=[rng.uniform(*cfg[k]) for k in ['mass_kg','friction','time_constant_s']]
            m=model(*param);d=mujoco.MjData(m)
            d.qpos[1]=rng.uniform(-.04,.04);d.qpos[2]=rng.uniform(-.012,.012);d.qpos[3]=rng.uniform(-.025,.025)
            mujoco.mj_forward(m,d)
            for j in range(32):
                if j%8==0: u=rng.uniform([-2.,-3.],[5.,3.])
                d.ctrl[:]=u;mujoco.mj_step(m,d)
            s=get(m,d);parents.append(s);pars.append(param);controls.append(d.ctrl.copy());acts.append(d.act.copy())
            trajectories=np.stack([[trace(m,d,s,mode,a)[0] for a in A] for mode in MODES])
            assert np.array_equal(trajectories[0],trajectories[3]), 'act-only restore failed'
            assert np.all(trajectories[:,:,0]==trajectories[0,0,0])
            assert np.isfinite(trajectories).all()
            results.append(trajectories)
        all_out.update({split+'_qpos':np.asarray(results),split+'_state':np.asarray(parents),split+'_params':np.asarray(pars),split+'_last_ctrl':np.asarray(controls),split+'_act':np.asarray(acts)})
        print(split,len(results),'native trajectories',len(results)*len(A)*len(MODES),flush=True)
    out=R/'results/native_rollouts.npz';np.savez_compressed(out,actions=A,horizons=H,offsets=OFF,**all_out)
    receipt={'mujoco':mujoco.__version__,'numpy':np.__version__,'protocol_sha256':hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest(),'rollout_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'states':'full mjSTATE_INTEGRATION','exact_restore':True}
    (R/'results/native_receipt.json').write_text(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
