"""MuJoCo contact dynamics on CPU, with SI coordinates."""
import numpy as np
import mujoco
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DT=.002
PULSE=80
RETURN=220
N=PULSE+RETURN
# A finite-mass pusher, a block with x/z translation, gravity, floor contact.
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
    </body></worldbody><actuator><motor joint="px" name="force" gear="1"/></actuator></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)

def initial(m):
    d=mujoco.MjData(m)
    for _ in range(150): mujoco.mj_step(m,d)
    return d

def copy(m,d):
    q=mujoco.MjData(m)
    q.qpos[:]=d.qpos;q.qvel[:]=d.qvel;q.qacc_warmstart[:]=d.qacc_warmstart;q.time=d.time
    mujoco.mj_forward(m,q)
    return q

def rollout(m,start,force):
    d=copy(m,start)
    # Pulse then retract pusher to its initial position by a bounded PD controller.
    # The object is NOT reset after evidence collection.
    trace=np.empty((N+1,6));trace[0]=np.r_[d.qpos,d.qvel]
    work=np.empty(N); contacts=np.zeros(N,np.int8); peak=np.zeros(N)
    for t in range(N):
        u=force if t<PULSE else np.clip(-180*d.qpos[2]-10*d.qvel[2],-18,18)
        d.ctrl[0]=u
        v0=d.qvel[2];mujoco.mj_step(m,d)
        work[t]=abs(u*(v0+d.qvel[2])*.5*DT)
        trace[t+1]=np.r_[d.qpos,d.qvel]
        for j in range(d.ncon):
            c=d.contact[j]
            if {int(c.geom1),int(c.geom2)}=={1,2}:
                contacts[t]=1
                f=np.zeros(6);mujoco.mj_contactForce(m,d,j,f);peak[t]=max(peak[t],abs(f[0]))
    return d,trace,work,contacts,peak
if __name__=='__main__':
    for m in [.25,.55]:
      for f in [.13,.34]:
        mod=model(m,f,.05,.03);d=initial(mod)
        print('regime',m,f,'initial',d.qpos)
        for a in [.5,1.5,3,5,8,12,16]:
          st,q,w,c,p=rollout(mod,d,a)
          print(a,round(st.qpos[0],4),round(st.qvel[0],4),round(w.sum(),4),round(p.max(),2),c.sum(),round(st.qpos[2],4))
