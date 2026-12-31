"""Evaluate state-feedback controllers on the PreplayWM Cube wall suite.
Use native OGBench MuJoCo dynamics and the publisher's post-step wall wrapper."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import pathlib,sys,json,hashlib,importlib.util, argparse, time,csv
import numpy as np
import mujoco
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R/'ogbench_source'))
from ogbench.manipspace.envs.cube_env import CubeEnv
spec=importlib.util.spec_from_file_location('source_ood',R/'source/preplaywm/ood_wrappers.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
Wall=mod.OODCubeWrapper
WALL_FILE=R/'suites/ogbcube_2b_ood_invisible_3d_wall.json'
TASKS=json.loads(WALL_FILE.read_text())['tasks']
BUDGET=200
LOW=np.array([.25,-.35]);HIGH=np.array([.60,.35])
def wrap_angle(x):return (x+np.pi)%(2*np.pi)-np.pi
def yawdiff(e,b):return min([wrap_angle(b+k*np.pi/2-e) for k in range(4)],key=abs)
def state(u):
    z=u.compute_ob_info()
    return np.array(z['proprio/effector_pos']),np.array(z['privileged/block_0_pos']),float(z['proprio/effector_yaw'][0]),float(z['privileged/block_0_yaw'][0]),float(z['proprio/gripper_contact'][0]),float(z['proprio/gripper_opening'][0])
def reset(env,task,wall,seed):
    u=env.unwrapped
    env.reset(seed=seed)
    assert u._model.nq==len(task['start_qpos']) and u._model.nv==len(task['start_qvel'])
    u._data.qpos[:]=task['start_qpos'];u._data.qvel[:]=task['start_qvel']
    if len(u._data.act):u._data.act[:]=0
    u._data.ctrl[:]=0
    u._data.ctrl[u._arm_actuator_ids]=u._data.qpos[u._arm_joint_ids]
    u._data.ctrl[u._gripper_actuator_ids]=255*np.clip(u._data.qpos[u._gripper_opening_joint_id]/.8,0,1)
    u._data.mocap_pos[u._cube_target_mocap_ids[0]]=task['goal_cube_pos']
    mujoco.mj_forward(u._model,u._data);u.pre_step();u.post_step()
    E,C,ey,cy,contact,opening=state(u)
    ee=np.linalg.norm(E-task['start_eff_pos']);ce=np.linalg.norm(C-task['start_cube_pos'])
    # Check end-effector and cube positions against the source task.
    assert ee<1e-5 and ce<1e-8,(ee,ce,E,task['start_eff_pos'])
    kw={k:task[k] for k in ['bar_center','bar_normal','half_len','half_thick','z_max','mass_mult']}
    if not wall:kw['bar_center']=None;kw['bar_normal']=None
    env.configure_ood(**kw)
    return ee,ce
def act(E,target,ey,cy,grip):
    a=np.zeros(5);a[:3]=np.clip((target-E)*20,-1,1)
    a[3]=np.clip(yawdiff(ey,cy)*3,-1,1) if cy is not None else 0
    a[4]=grip
    return a
class Nav:
    """Fixed waypoint controller and stall-triggered detour, same interface.
    No obstacle pose, collision flag, wall dimensions or simulator model queried.
    A bounded detour uses observed stalls and workspace bounds before retrying.
    """
    def __init__(self,mode):
        self.mode=mode;self.stall=0;self.plan=[];self.last=None;self.route_count=0;self.side_sign=0
    def clear(self):self.stall=0;self.plan=[];self.last=None;self.side_sign=0
    def target(self,E,target):
        if self.mode=='direct':return target
        if self.plan:
            if np.linalg.norm(E[:2]-self.plan[0][:2])<.025:
                self.plan.pop(0);self.stall=0;self.last=None
            if self.plan:return self.plan[0]
        return target
    def update(self,before,after,requested,goal,active):
        if self.mode=='direct' or not active:return
        d=requested[:2]-before[:2];n=np.linalg.norm(d)
        if n<.035 or abs(requested[2]-before[2])>.045:
            self.stall=0;return
        gain=float((after[:2]-before[:2])@d/n)
        self.stall=self.stall+1 if gain<.004 else 0
        if self.stall<3:return
        self.stall=0;self.route_count+=1
        # Normalize goal direction; if inside a stalled route, reset from the latest pose.
        g=goal[:2]-after[:2];g=g/(np.linalg.norm(g)+1e-12);t=np.array([-g[1],g[0]])
        if self.route_count>1 and self.plan:self.side_sign=-self.side_sign
        else:
            d0=np.linalg.norm(np.clip(after[:2]+t*.20,LOW+.012,HIGH-.012)-after[:2])
            d1=np.linalg.norm(np.clip(after[:2]-t*.20,LOW+.012,HIGH-.012)-after[:2])
            self.side_sign=1 if d0>=d1 else -1
        t=t*self.side_sign
        A=np.clip(after[:2]-.055*g,LOW+.012,HIGH-.012)
        B=np.clip(A+.20*t,LOW+.012,HIGH-.012)
        C=np.clip(B+.20*g,LOW+.012,HIGH-.012)
        self.plan=[np.r_[p,goal[2]] for p in (A,B,C)]
def episode(env,task,mode,wall,seed,frames=False):
    ee,ce=reset(env,task,wall,seed);u=env.unwrapped
    goal=np.array(task['goal_cube_pos']);nav=Nav(mode)
    # Finite-state controller: approach open, align, close, lift, move, lower, release.
    phase='approach';grasp_wait=0;phase_age=0;trace=[];actions=[];images=[];events=0
    for i in range(BUDGET):
        E,C,ey,cy,contact,opening=state(u)
        trace.append(np.r_[E,C,ey,cy,contact,opening,nav.route_count,env.ood_hits])
        if frames and i in [0,20,40,60,100,150,199]:
            try:images.append((i,u.render()))
            except Exception:pass
        # Official paper 4cm cube-position radius; report final and first-hit separately.
        if np.linalg.norm(C-goal)<=.04:
            return dict(success=True,first_success=i,terminal_distance=float(np.linalg.norm(C-goal)),initial_eff_error=ee,initial_cube_error=ce,hits=env.ood_hits,detours=nav.route_count,phase=phase,trace=np.array(trace),actions=np.array(actions),frames=images)
        phase_age+=1
        oldphase=phase
        if phase=='approach':
            target=np.r_[C[:2],max(.19,C[2]+.12)];grip=-1;yy=cy
            if np.linalg.norm(E-target)<.027:phase='descend'
        elif phase=='descend':
            target=C.copy();target[2]=max(.025,target[2]);grip=-1;yy=cy
            if np.linalg.norm(E-target)<.013 and abs(yawdiff(ey,cy))<.12:phase='grasp';grasp_wait=0
        elif phase=='grasp':
            target=C.copy();target[2]=max(.025,target[2]);grip=1;yy=cy
            grasp_wait+=1
            if grasp_wait>=6:phase='lift'
        elif phase=='lift':
            target=np.r_[E[:2],.21];grip=1;yy=None
            if E[2]>.18:
                if C[2]<.075 or np.linalg.norm(C-E)>.075:phase='approach'
                else:phase='transport'
        elif phase=='transport':
            target=np.r_[goal[:2]+(E[:2]-C[:2]),.21];grip=1;yy=None
            if np.linalg.norm(C[:2]-goal[:2])<.023 and not nav.plan:phase='lower'
            if C[2]<.075 or np.linalg.norm(C-E)>.085:phase='approach'
        elif phase=='lower':
            target=goal+(E-C);target[2]=max(.025,target[2]);grip=1;yy=None
            if np.linalg.norm(C-goal)<.025:phase='release'
            if C[2]<.045 and np.linalg.norm(C[:2]-goal[:2])>.035:phase='approach'
        else:
            target=goal+(E-C);target[2]=max(.025,target[2]);grip=-1;yy=None
            if phase_age>10:phase='approach'
        if phase!=oldphase:phase_age=0;nav.clear();events+=1
        active=oldphase in ['approach','transport'] and phase==oldphase and abs(target[2]-E[2])<.045
        request=nav.target(E,target) if active else target
        a=act(E,request,ey,yy,grip);actions.append(a)
        # Execute the released wrapper's analytic wall intervention.
        env.step(a)
        E1,C1,*_=state(u);nav.update(E,E1,request,target,active)
    E,C,*_=state(u);trace.append(np.r_[E,C,0,0,0,0,nav.route_count,env.ood_hits])
    return dict(success=bool(np.linalg.norm(C-goal)<=.04),first_success=BUDGET if np.linalg.norm(C-goal)<=.04 else -1,terminal_distance=float(np.linalg.norm(C-goal)),initial_eff_error=ee,initial_cube_error=ce,hits=env.ood_hits,detours=nav.route_count,phase=phase,trace=np.array(trace),actions=np.array(actions),frames=images)
def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=50);a=p.parse_args()
    base=CubeEnv(env_type='single',ob_type='states',mode='task',terminate_at_goal=False,visualize_info=False,pixel_transparent_arm=False,width=224,height=224)
    base.reset(seed=2026122500);env=Wall(base)
    out=R/'results';out.mkdir(exist_ok=True)
    for j in range(a.start,a.stop):
        t=TASKS[j]
        for mode,wall in [('direct',False),('direct',True),('detour',True)]:
            # All modes same source reset, action interface, 200-step budget.
            tag=f'{j:02d}_{mode}_wall{int(wall)}'
            res=episode(env,t,mode,wall,seed=2026122500+j,frames=(j==0))
            arr={k:res.pop(k) for k in ['trace','actions','frames']}
            np.savez_compressed(out/(tag+'.npz'),trace=arr['trace'],actions=arr['actions'])
            if arr['frames']:
                np.savez_compressed(out/(tag+'_frames.npz'),steps=np.array([x[0] for x in arr['frames']]),rgb=np.stack([x[1] for x in arr['frames']]))
            (out/(tag+'.json')).write_text(json.dumps(dict(case=j,ep_idx=t['ep_idx'],step_idx=t['step_idx'],mode=mode,wall=wall,**res),indent=2))
            print(tag,res,flush=True)
    env.close()
if __name__=='__main__':main()
