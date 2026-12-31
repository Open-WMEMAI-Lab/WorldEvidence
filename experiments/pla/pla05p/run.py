"""Compare deadline scoring in native continuous execution using equal candidate menus and rollout steps."""
import pathlib,sys,json,hashlib,numpy as np,mujoco
R=pathlib.Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
sys.path.insert(0,str(R.parent/'repro_ijk/WorldEvidence_PLA05IJK/pla05j'))
from base_native import model,A
from closed_loop import execute,nominal
from menu_experiment import menu,rollout,normalize,rotate

def rollout_at(m,qpos,qvel,act,tau,seq,score_step):
    m.actuator_dynprm[:,0]=tau
    d=mujoco.MjData(m);d.qpos[:]=qpos;d.qvel[:]=qvel;d.act[:]=act;mujoco.mj_forward(m,d)
    step=0;end=None
    for cmd in seq:
        d.ctrl[:]=cmd
        for j in range(20):
            mujoco.mj_step(m,d);step+=1
            if step==score_step:end=d.qpos[2:4].copy()
    assert step==60 and end is not None
    return end

def main():
    rng=np.random.default_rng(P['seed']);methods=P['methods'];out=[];goals_all=[];control=[];params=[];stepcount=0
    for i in range(P['contexts']):
        mass=rng.uniform(.16,.24);fric=rng.uniform(.48,.72)
        a=rng.uniform(.05,.09);b=rng.uniform(.18,.26);c=rng.uniform(.04,.09)
        init=[rng.uniform(-.02,.02),rng.uniform(-.008,.008),rng.uniform(-.012,.012)]
        cmds=rng.uniform([-3,-2],[1,2],size=(15,2));noise=rng.normal(0,1e-5,(481,2))
        delta=rng.choice([-.012,0.,.012]);off=np.array([[.025,0],[.050,delta],[.075,0]])
        params.append([mass,fric,a,b,c]);ss=[];cs=[]
        for name in methods:
            m=model(mass,fric,a);d=mujoco.MjData(m);d.qpos[1:4]=init;mujoco.mj_forward(m,d);v=[d.qvel[:2].copy()+noise[0]];u=[];free=[]
            for k in range(120):execute(m,d,cmds[k//8],1,v,u,free,noise,rng,a)
            gs=d.qpos[2:4].copy()+off
            if name==methods[0]:goals_all.append(gs.copy())
            else:assert np.array_equal(gs,goals_all[-1])
            poses=[d.qpos[2:4].copy()];cl=[]
            for k in range(0,360,20):
                g=gs[k//120];tau=b if k<240 else c
                h=nominal(u);p=d.qpos.copy();vv=d.qvel.copy()
                ca=menu(p,g,True)
                assert ca.shape[0]*ca.shape[1]*20==1500
                stepcount+=1500
                score_step=60 if name=='fixed_horizon' else min(60,120-(k%120))
                pred=np.stack([rollout_at(m,p,vv,h,.1,seq,score_step) for seq in ca])
                j=int(np.linalg.norm(pred-g,axis=1).argmin());cmd=ca[j,0];cl.append(cmd)
                execute(m,d,cmd,20,v,u,free,noise,rng,tau);poses.append(d.qpos[2:4].copy())
            ss.append(poses);cs.append(cl)
        out.append(ss);control.append(cs)
        if (i+1)%8==0:print('contexts',i+1,flush=True)
    tr=np.array(out);g=np.array(goals_all);dist=np.linalg.norm(tr[:,:, [6,12,18],:]-g[:,None],axis=-1)*1000;suc=dist<=10
    idx=np.random.default_rng(2026122524).integers(0,len(tr),(2000,len(tr)))
    delta=dist[:,0].mean(1)-dist[:,1].mean(1)
    diff=suc[:,1].sum(1)-suc[:,0].sum(1)
    metrics={}
    for j,n in enumerate(methods):metrics[n]={'stage_mean_mm':dist[:,j].mean(0).tolist(),'stage_success':suc[:,j].sum(0).tolist(),'all_three_success':int(suc[:,j].all(1).sum()),'mean_goal_error_mm':float(dist[:,j].mean()),'mean_completed_goals':float(suc[:,j].sum(1).mean())}
    s={'contexts':len(tr),'simulated_planning_integration_steps':stepcount,'metrics':metrics,'fixed_minus_aligned_mm':float(delta.mean()),'paired_ci95_mm':np.quantile(delta[idx].mean(1),[.025,.975]).tolist(),'aligned_minus_fixed_completed_goals':float(diff.mean()),'goal_count_ci95':np.quantile(diff[idx].mean(1),[.025,.975]).tolist(),'mujoco':mujoco.__version__}
    np.savez_compressed(R/'results/trajectories.npz',trajectory_xy=tr,goals=g,controls=control,params=params,dist_mm=dist,success=suc)
    (R/'results/summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
if __name__=='__main__':main()
