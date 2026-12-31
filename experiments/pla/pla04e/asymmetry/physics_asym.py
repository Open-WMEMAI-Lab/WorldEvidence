"""Simulate the offset center-of-mass body in MuJoCo."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,mujoco
from physics import initial,batch,N
ROOT=Path(__file__).resolve().parent
def model(mass,friction,half_y,com_y,offset,half_x=.05,height=.03):
    # A physically plausible internal rectangular mass distribution shifted laterally.
    # Interior cuboid half-sizes are smaller than the contact geometry.
    dims=np.array([.038,.55*half_y,.02])
    assert abs(com_y)+dims[1]<half_y
    inertia=mass/3*np.array([dims[1]**2+dims[2]**2,dims[0]**2+dims[2]**2,dims[0]**2+dims[1]**2])
    xml=f"""<mujoco model="asymmetric_body">
    <compiler angle="radian"/><option timestep=".002" integrator="implicitfast" gravity="0 0 -9.81" iterations="80" tolerance="1e-12"/>
    <default><geom solref=".008 1" solimp=".95 .99 .001" condim="3" friction=".01 .001 .001"/></default>
    <worldbody><geom name="floor" type="plane" size="2 2 .1" friction="{friction} .001 .001"/>
    <body name="object" pos="0 0 {height+.0001}">
    <inertial pos="0 {com_y} 0" mass="{mass}" diaginertia="{' '.join(map(str,inertia))}"/>
    <joint name="x" type="slide" axis="1 0 0" damping=".04"/><joint name="y" type="slide" axis="0 1 0" damping=".04"/>
    <joint name="z" type="slide" axis="0 0 1" damping=".05"/><joint name="yaw" type="hinge" axis="0 0 1" damping=".00015"/>
    <geom name="box" type="box" size="{half_x} {half_y} {height}" friction="{friction} .001 .001"/>
    </body><body name="pusher" pos="{-half_x-.025-.008} {offset} {height}">
    <joint name="px" type="slide" axis="1 0 0" damping=".15"/>
    <geom name="tip" type="sphere" size=".025" mass=".15" friction=".01 .001 .001"/><site name="touch" type="sphere" size=".027"/>
    </body></worldbody><actuator><position joint="px" name="servo" kp="100" kv="4" forcerange="-18 18"/></actuator>
    <sensor><actuatorfrc actuator="servo"/><touch site="touch"/></sensor></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)
if __name__=='__main__':
    for mass,fr,width,com in [(.25,.13,.060,.012),(.55,.34,.060,.012),(.65,.42,.075,.018)]:
      print('parameters',mass,fr,width,com)
      for sign in [-1,1]:
        print('sign',sign)
        for off in [0,-.024,-.012,.012,.024]:
            m=model(mass,fr,width,sign*com,off);s,w=initial(m);q,e,wo,pe=batch(m,s,w,[.04,.06,.08,.10,.12,.14,.16])
            print('offset',off,np.round(q[:,-1,[1,2,4]],4).tolist())
