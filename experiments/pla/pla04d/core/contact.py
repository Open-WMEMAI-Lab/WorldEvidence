"""MuJoCo contact experiment, finite-effort pusher; CPU rollout in MuJoCo C++."""
import numpy as np
import mujoco
from mujoco import rollout as mr
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DT=.002; PULSE=80; RETURN=220; N=PULSE+RETURN
def model(mass, friction, halfwidth, height):
    xml=f"""<mujoco model="contact_evidence">
    <compiler angle="radian"/><option timestep="{DT}" integrator="implicitfast" gravity="0 0 -9.81" iterations="50"/>
    <default><geom solref=".008 1" solimp=".95 .99 .001" condim="3" friction=".01 .001 .001"/></default>
    <worldbody><geom name="floor" type="plane" size="2 2 .1" friction="{friction} .001 .001"/>
    <body name="block" pos="0 0 {height+.0001}">
    <joint name="bx" type="slide" axis="1 0 0" damping=".04"/><joint name="bz" type="slide" axis="0 0 1" damping=".05"/>
    <geom name="object" type="box" size="{halfwidth} .045 {height}" mass="{mass}" friction="{friction} .001 .001"/>
    </body><body name="pusher" pos="{-halfwidth-.025-.008} 0 {height}">
    <joint name="px" type="slide" axis="1 0 0" damping=".15"/>
    <geom name="tip" type="sphere" size=".025" mass=".15" friction=".01 .001 .001"/>
    <site name="touch" type="sphere" size=".027"/>
    </body></worldbody><actuator><position joint="px" name="servo" kp="100" kv="4" forcerange="-18 18"/></actuator>
    <sensor><actuatorfrc actuator="servo"/><touch site="touch"/></sensor>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)
def initial(m):
    d=mujoco.MjData(m)
    for _ in range(150): mujoco.mj_step(m,d)
    state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_FULLPHYSICS));mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_FULLPHYSICS)
    return state,d.qacc_warmstart.copy()
def batch(m,start,warm,targets):
    targets=np.asarray(targets,dtype=float)
    ctl=np.zeros((len(targets),N,1));ctl[:,:PULSE,0]=targets[:,None]
    st=np.repeat(np.asarray(start)[None,:],len(targets),0) if np.asarray(start).ndim==1 else np.asarray(start)
    ws=np.repeat(np.asarray(warm)[None,:],len(targets),0) if np.asarray(warm).ndim==1 else np.asarray(warm)
    states,sensors=mr.rollout(m,mujoco.MjData(m),initial_state=st,initial_warmstart=ws,control=ctl)
    # rollout sensor sample is computed before state integration. Work uses force at start of step times actual joint displacement.
    pos=np.concatenate([st[:,None,1:4],states[:,:,1:4]],axis=1)
    work=np.sum(np.abs(sensors[:,:,0]*np.diff(pos[:,:,2],axis=1)),axis=1)
    # Sensors and state are retained. End warmstart is not returned: zero for both continuation arms,
    # Restart the numerical solver while retaining physical state.
    peak=sensors[:,:,1].max(1)
    return states,sensors,work,peak
if __name__=='__main__':
    for mass in [.25,.55]:
      for fr in [.13,.34]:
        m=model(mass,fr,.05,.03);s,w=initial(m)
        a=np.array([.008,.02,.04,.06,.08,.12,.18,.25,.35])
        q,f,work,peak=batch(m,s,w,a)
        print(mass,fr,np.round(np.c_[a,q[:,-1,1],q[:,-1,4],work,peak],4))
