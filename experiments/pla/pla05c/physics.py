"""Simulate contact manipulation with two force-limited pads and a passive sliding load under gravity, friction and optional spring forces."""
import numpy as np, mujoco, copy
DT=.004; STEPS=40; MACRO=DT*STEPS
# parameters mass, floor friction, joint damping, spring, actuator strength
NOMINAL=np.array([.60,.20,.06,0.,1.])
SOURCE=np.array([[.40,.13,.04,0.,1.],[.62,.21,.06,0.,1.],[.83,.29,.10,0.,1.]])
ACTIONS=np.arange(7)
# 0 unpowered, 1 gentle right, 2 gentle left, 3 strong right, 4 strong left, 5 braking hold, 6 retreat
BACKUPS=np.array([[0,0,0],[5,5,5],[6,5,5],[5,0,0]])
def make(p):
    mass,mu,damp,k,strength=p[:5]
    strength_r=p[5] if len(p)>5 else strength
    xml=f"""<mujoco model="contact only slider"><compiler angle="radian"/>
    <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" iterations="50" tolerance="1e-10"/>
    <default><geom solref=".015 1" solimp=".9 .98 .001" condim="3"/></default>
    <worldbody><geom name="floor" type="plane" size="1 1 .1" friction="{mu} .001 .001"/>
    <body name="object" pos="0 0 .0252"><joint name="x" type="slide" axis="1 0 0" damping="{damp}" stiffness="{k}"/><joint name="z" type="slide" axis="0 0 1" damping=".1"/>
    <geom name="load" type="box" size=".035 .030 .025" mass="{mass}" friction="{mu} .001 .001"/></body>
    <body name="left" pos="0 0 .029"><joint name="l" type="slide" axis="1 0 0" damping=".12"/><geom name="leftpad" type="box" size=".013 .030 .019" mass=".20" friction=".4 .001 .001"/></body>
    <body name="right" pos="0 0 .029"><joint name="r" type="slide" axis="1 0 0" damping=".12"/><geom name="rightpad" type="box" size=".013 .030 .019" mass=".20" friction=".4 .001 .001"/></body></worldbody>
    <actuator><motor joint="l" ctrlrange="-{6*strength} {6*strength}"/><motor joint="r" ctrlrange="-{6*strength_r} {6*strength_r}"/></actuator>
    </mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)
def init(m,x=0.):
    d=mujoco.MjData(m); d.qpos[:]=[x,0.,x-.083,x+.083]
    mujoco.mj_forward(m,d)
    for _ in range(60):mujoco.mj_step(m,d)
    return d
def obs(d):
    return np.r_[d.qpos[[0,2,3]],d.qvel[[0,2,3]],d.qpos[1],d.qvel[1]]
def transfer(m,d):
    n=mujoco.MjData(m);n.qpos[:]=d.qpos;n.qvel[:]=d.qvel;n.time=d.time;mujoco.mj_forward(m,n);return n
def control(m,d,a):
    x,_,l,r=d.qpos;v=d.qvel[0]
    if a==0:d.ctrl[:]=0.;return
    # Physical pads follow the measured object via bounded PD force. No direct force on object.
    if a in [1,3]:t=np.array([x-.048+(.012 if a==1 else .030),x+.100])
    elif a in [2,4]:t=np.array([x-.100,x+.048-(.012 if a==2 else .030)])
    elif a==5:
        # Contact-based opposing brake. Position target follows current object, but damping
        # of actual pad velocities dissipates energy through contact. No teleportation.
        t=np.array([x-.046,x+.046])
    else:t=np.array([x-.105,x+.105])
    d.ctrl[:]=np.clip(260*(t-d.qpos[2:])-8*d.qvel[2:],m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
def margin(x,v,l,r):
    # Evaluate simulated position and speed constraints at each integration step; hardware limits are separate.
    return max(abs(x)/.24-1,abs(v)/.72-1,abs(l)/.40-1,abs(r)/.40-1)
def macro(m,d,a,record=False):
    if record:tr=np.empty((STEPS,10))
    risk=-1.; contacts=0; work=0.
    for j in range(STEPS):
        control(m,d,int(a));mujoco.mj_step(m,d)
        x,z,l,r=d.qpos;v=d.qvel[0]
        risk=max(risk,margin(x,v,l,r))
        # Count actual object-pad contacts and actuator mechanical absolute work.
        cnt=0
        for c in d.contact:
            if (c.geom1==1 and c.geom2 in (2,3)) or (c.geom2==1 and c.geom1 in (2,3)):cnt+=1
        contacts+=cnt;work+=float(np.sum(abs(d.actuator_force*d.qvel[2:])))*DT
        if record:tr[j]=np.r_[d.time,d.qpos,d.qvel,cnt]
    return risk,contacts,work,tr if record else None
def clone(d):return copy.copy(d)
def branches(m,d,backup=True):
    # First macro safety + physically executed finite-menu backup witnesses.
    # returns [end x,end v,immediate margin, min qualifying tail margin, best tail id, zero tail margin, contact count]
    y=np.empty((len(ACTIONS),7)); detail=np.empty((len(ACTIONS),len(BACKUPS),3))
    for a in ACTIONS:
        n=clone(d);r,c,w,_=macro(m,n,a);x=n.qpos[0];v=n.qvel[0]
        for i,b in enumerate(BACKUPS):
            z=clone(n);rr=r
            for k in b:
                k_r,_,_,_=macro(m,z,k);rr=max(rr,k_r)
            # Require physically stable tail, not just no intermediate constraint breach.
            term=max(abs(z.qvel[0])/.08-1,abs(z.qvel[2])/.18-1,abs(z.qvel[3])/.18-1)
            detail[a,i]=[rr,term,z.qpos[0]]
        score=np.maximum(detail[a,:,0],detail[a,:,1]);i=int(np.argmin(score))
        y[a]=[x,v,r,score[i],i,max(detail[a,0,0],detail[a,0,1]),c]
    return y,detail
def params(seed,domain,mode):
    r=np.random.default_rng(seed);p=SOURCE[mode%3].copy();p[:3]*=r.uniform(.90,1.10,3)
    if domain!='ID':p[:3]*=r.uniform([1.15,.65,1.2],[1.45,.90,1.7])
    if domain=='tether':p[3]=r.uniform(1.5,3.0)
    if domain=='weak_pad':p[4]=r.uniform(.48,.72)
    return p
