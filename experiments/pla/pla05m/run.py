import sys, pathlib, json, numpy as np, mujoco, hashlib
R=pathlib.Path(__file__).resolve().parent
P=json.loads((R/'protocol.json').read_text())
src=R.parent/'repro_ijk'/'WorldEvidence_PLA05IJK'/'pla05j'
sys.path.insert(0,str(src))
from base_native import model
from closed_loop import execute, hypothesis, fit, TAUS, nominal
from menu_experiment import menu, rollout
def get_fit(v,u,free,start):
    f=fit(np.asarray(v),np.asarray(u),np.asarray(free),start)
    if f is None:return None
    a,w=f;i=int(w.argmax());return float(TAUS[i]),a[i]
def est(mode,v,u,free,tau,act,previous):
    if mode=='nominal':return .1,nominal(u),False
    if mode=='oracle':return tau,act.copy(),False
    if mode in ('full_history','recent_history'):
        t,a,fb=hypothesis('all_history' if mode=='full_history' else 'recent_contact_free',np.asarray(v),np.asarray(u),np.asarray(free),tau,act,previous)
        return t[0],a[0],fb
    full=get_fit(v,u,free,0);fresh=get_fit(v,u,free,max(0,len(u)-20))
    if full is None and fresh is None:
        t,a,fb=hypothesis('recent_contact_free',np.asarray(v),np.asarray(u),np.asarray(free),tau,act,previous)
        return t[0],a[0],True
    if full is None:return *fresh,False
    if fresh is None:return *full,True
    chosen=fresh if max(fresh[0]/full[0],full[0]/fresh[0])>1.7 else full
    return *chosen,False
def main():
    rng=np.random.default_rng(P['seed']);methods=P['methods']
    traj=[];all_goals=[];all_ctrl=[];all_est=[];all_parameters=[];rollouts=0
    for i in range(P['contexts']):
        mass=rng.uniform(*P['mass_kg']);fric=rng.uniform(*P['friction'])
        a=rng.uniform(*P['initial_lag_seconds']);b=rng.uniform(*P['switched_lag_seconds']);c=rng.uniform(*P['return_lag_seconds'])
        init=[rng.uniform(-.02,.02),rng.uniform(-.008,.008),rng.uniform(-.012,.012)]
        # old-regime informative command history; no physical changes during warmup.
        cmds=rng.uniform([-3,-2],[1,2],size=(15,2));noise=rng.normal(0,P['noise_std_m_per_s'],(481,2))
        delta=rng.choice([-.012,0.,.012]);off=np.array([[.025,0],[.050,delta],[.075,0]])
        all_parameters.append([mass,fric,a,b,c]);ps=[];cs=[];es=[]
        for method in methods:
            m=model(mass,fric,a);d=mujoco.MjData(m);d.qpos[1:4]=init;mujoco.mj_forward(m,d)
            v=[d.qvel[:2].copy()+noise[0]];u=[];free=[]
            for k in range(120):execute(m,d,cmds[k//8],1,v,u,free,noise,rng,a)
            goals=d.qpos[2:4].copy()+off
            if method==methods[0]:all_goals.append(goals)
            else:assert np.array_equal(goals,all_goals[-1])
            poses=[d.qpos[2:4].copy()];ctrls=[];ests=[];prev=None
            for k in range(0,360,20):
                phase=k//120
                # A -> B -> A, without reset, switched at first deployment and at phase 3.
                truth=b if phase<2 else c
                t,h,fb=est(method,v,u,free,truth,d.act.copy(),prev)
                prev=(np.repeat(t,5),np.repeat(h[None],5,axis=0),len(u))
                ests.append([t,truth,np.linalg.norm(h-d.act),float(fb)])
                cand=menu(d.qpos,goals[phase],True);p=d.qpos.copy();vv=d.qvel.copy()
                pred=np.stack([rollout(m,p,vv,h,t,seq) for seq in cand]);rollouts+=len(cand)
                j=int(np.linalg.norm(pred-goals[phase],axis=1).argmin())
                controls=cand[j,0];execute(m,d,controls,20,v,u,free,noise,rng,truth)
                ctrls.append(controls);poses.append(d.qpos[2:4].copy())
            ps.append(poses);cs.append(ctrls);es.append(ests)
        traj.append(ps);all_ctrl.append(cs);all_est.append(es)
        if (i+1)%4==0:print('contexts',i+1,flush=True)
    t=np.array(traj);g=np.array(all_goals);estimates=np.array(all_est)
    err=1000*np.linalg.norm(t[:,:, [6,12,18],:]-g[:,None,:,:],axis=-1)
    succ=err<=10;bs=np.random.default_rng(2026122520).integers(0,len(t),(2000,len(t)))
    metrics={}
    for j,name in enumerate(methods):
        metrics[name]={'mean_stage_mm':err[:,j].mean(0).tolist(),'stage_success_count':succ[:,j].sum(0).tolist(),
          'all_three_success_count':int(succ[:,j].all(1).sum()),'mean_completed_goals':float(succ[:,j].sum(1).mean()),
          'mean_goal_error_mm':float(err[:,j].mean()),'mean_tau_error_s':float(np.abs(estimates[:,j,:,0]-estimates[:,j,:,1]).mean()),
          'mean_activation_error_N':float(estimates[:,j,:,2].mean())}
    pair={}
    for j,name in enumerate(methods[1:],1):
        diff=err[:,0].mean(1)-err[:,j].mean(1);pair[name]={'nominal_minus_method_mm':float(diff.mean()),'ci95_mm':np.quantile(diff[bs].mean(1),[.025,.975]).tolist()}
    diff=err[:,2].mean(1)-err[:,3].mean(1);pair['witness_vs_recent']={'recent_minus_witness_mm':float(diff.mean()),'ci95_mm':np.quantile(diff[bs].mean(1),[.025,.975]).tolist()}
    np.savez_compressed(R/'results/trajectories.npz',trajectory_xy=t,goals=g,controls=all_ctrl,parameters=all_parameters,estimated=estimates,error_mm=err,success=succ)
    out={'contexts':len(t),'rollouts':rollouts,'mujoco':mujoco.__version__,'metrics':metrics,'paired':pair,'protocol_sha256':hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest()}
    (R/'results/summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
