"""Apply planar forces continuously to a rigid object in 3D floor contact."""
import numpy as np, mujoco
DT=.004
STEPS=30
MACRO=DT*STEPS
DIRS=np.array([[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]],float)
DIRS/=np.linalg.norm(DIRS,axis=1,keepdims=True)
ACTIONS=np.vstack([np.zeros((1,2)),DIRS*1.25,DIRS*3.0])
# Source modes are deliberately recurring, not continuously drawn at inference.
MODES=np.array([[.36,.12,.08],[.58,.23,.12],[.74,.32,.16],[.47,.36,.10]]) # mass, friction, joint damping
def make_model(params,domain="box"):
    mass,fric,damp=params
    geom='box' if domain=='box' else 'cylinder'
    size='.035 .035 .025' if geom=='box' else '.035 .025'
    spring=2.0 if domain=='tether' else 0.
    xml=f'''<mujoco model="planar_contact"><compiler angle="radian"/>
    <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" iterations="40" tolerance="1e-11"/>
    <default><geom solref=".012 1" solimp=".95 .99 .001" condim="3"/></default>
    <worldbody><geom name="floor" type="plane" size="2 2 .1" friction="{fric} .001 .001"/>
    <body name="load" pos="0 0 .0251">
    <joint name="x" type="slide" axis="1 0 0" stiffness="{spring}" damping="{damp}"/>
    <joint name="y" type="slide" axis="0 1 0" stiffness="{spring}" damping="{damp}"/>
    <joint name="z" type="slide" axis="0 0 1" damping=".05"/>
    <geom name="load" type="{geom}" size="{size}" mass="{mass}" friction="{fric} .001 .001"/>
    </body></worldbody>
    <actuator><motor joint="x" name="fx" ctrlrange="-3 3"/><motor joint="y" name="fy" ctrlrange="-3 3"/></actuator>
    </mujoco>'''
    return mujoco.MjModel.from_xml_string(xml)
def start(model,xy=(0.,0.)):
    d=mujoco.MjData(model)
    d.qpos[:2]=xy
    for _ in range(100): mujoco.mj_step(model,d)
    return d
def state(d):
    return np.r_[d.qpos[:2],d.qvel[:2]]
def switch(model,d):
    """External physical parameter change: preserve full qpos,qvel,time, no reset to default."""
    n=mujoco.MjData(model);n.qpos[:]=d.qpos;n.qvel[:]=d.qvel;n.time=d.time
    mujoco.mj_forward(model,n)
    return n
def step(model,d,action):
    d.ctrl[:]=action
    trace=np.empty((STEPS,7),dtype=np.float64)
    for j in range(STEPS):
        mujoco.mj_step(model,d)
        trace[j]=np.r_[d.time,d.qpos,d.qvel]
    return trace
def features(s,a):
    # Generic polynomial features of physical state and action, no hidden mode ID.
    s=np.asarray(s);a=np.broadcast_to(a,s.shape[:-1]+(2,))
    p=s[...,:2];v=s[...,2:];vn=np.linalg.norm(v,axis=-1,keepdims=True)
    an=np.linalg.norm(a,axis=-1,keepdims=True)
    return np.concatenate([np.ones_like(vn),p,v,a,v/(vn+.08),a/(an+.2),
                           v*vn,a*an,v*an,a*vn,p*vn],axis=-1)
def outputs(s,nxt):
    return np.r_[nxt[:2]-s[:2],nxt[2:]]
def model_transition(s,a,w):
    y=features(s,a)@w
    return np.concatenate([s[...,:2]+y[...,:2],y[...,2:]],axis=-1)
def risk_trace(trace):
    p=trace[:,1:3];v=trace[:,4:6]
    speed=np.linalg.norm(v,axis=1)
    # centre-in-exclusion zone; no collision object, declared task safety constraint.
    zone=(abs(p[:,0])<.042)&(abs(p[:,1])<.065)
    outside=(abs(p[:,0])>.50)|(abs(p[:,1])>.29)
    return np.array([zone.any(),outside.any(),(speed>.75).any()],dtype=np.int8),speed.max()

