"""Planar free-translation/yaw object and force-limited offset pusher; real MuJoCo."""
import numpy as np,mujoco
from mujoco import rollout as mr
DT=.002; PULSE=80; N=300
def model(mass,friction,half_y,offset,half_x=.05,height=.03):
    xml=f"""<mujoco model="conditional_relevance">
    <compiler angle="radian"/><option timestep="{DT}" integrator="implicitfast" gravity="0 0 -9.81" iterations="80" tolerance="1e-12"/>
    <default><geom solref=".008 1" solimp=".95 .99 .001" condim="3" friction=".01 .001 .001"/></default>
    <worldbody><geom name="floor" type="plane" size="2 2 .1" friction="{friction} .001 .001"/>
    <body name="object" pos="0 0 {height+.0001}">
    <joint name="x" type="slide" axis="1 0 0" damping=".04"/>
    <joint name="y" type="slide" axis="0 1 0" damping=".04"/>
    <joint name="z" type="slide" axis="0 0 1" damping=".05"/>
    <joint name="yaw" type="hinge" axis="0 0 1" damping=".00015"/>
    <geom name="box" type="box" size="{half_x} {half_y} {height}" mass="{mass}" friction="{friction} .001 .001"/>
    </body><body name="pusher" pos="{-half_x-.025-.008} {offset} {height}">
    <joint name="px" type="slide" axis="1 0 0" damping=".15"/>
    <geom name="tip" type="sphere" size=".025" mass=".15" friction=".01 .001 .001"/>
    <site name="touch" type="sphere" size=".027"/>
    </body></worldbody><actuator><position joint="px" name="servo" kp="100" kv="4" forcerange="-18 18"/></actuator>
    <sensor><actuatorfrc actuator="servo"/><touch site="touch"/></sensor></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)
def initial(m):
    d=mujoco.MjData(m)
    for _ in range(150):mujoco.mj_step(m,d)
    s=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_FULLPHYSICS));mujoco.mj_getState(m,d,s,mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return s,d.qacc_warmstart.copy()
def batch(m,start,warm,targets):
    targets=np.asarray(targets,dtype=float);controls=np.zeros((len(targets),N,1));controls[:,:PULSE,0]=targets[:,None]
    s,sen=mr.rollout(m,mujoco.MjData(m),initial_state=np.repeat(start[None],len(targets),0),initial_warmstart=np.repeat(warm[None],len(targets),0),control=controls)
    pos=np.concatenate([np.full((len(targets),1),start[5]),s[:,:,5]],axis=1)
    work=np.sum(abs(sen[:,:,0]*np.diff(pos,axis=1)),axis=1);peak=sen[:,:,1].max(1)
    return s,sen,work,peak
if __name__=='__main__':
    for mass,fr in [(.25,.13),(.55,.34),(.40,.22)]:
     for off in [0,.012,.024,.032]:
      print('mass,fr,offset',mass,fr,off)
      for hy in [.042,.075]:
        m=model(mass,fr,hy,off);s,w=initial(m);a=np.array([.02,.04,.06,.08,.10,.12,.15]);q,f,wo,pk=batch(m,s,w,a)
        print('hy',hy,np.round(np.c_[a,q[:,-1,[1,2,4]],wo,pk],4))
