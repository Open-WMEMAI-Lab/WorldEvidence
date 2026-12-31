import json,pathlib,numpy as np,mujoco
from base_native import model,A
R=pathlib.Path(__file__).resolve().parent
P=json.loads((R/'closed_loop_protocol.json').read_text())
DT=.004; MASS=.4; DAMP=4.; RHO=1/(1+DT*DAMP/MASS)
TAUS=np.geomspace(.025,.30,61)
ALPHA=np.exp(-DT/TAUS)
def contact(d):
    return any({int(c.geom1),int(c.geom2)}=={1,2} for c in d.contact)
def segments(free,start):
    idx=np.flatnonzero(free & (np.arange(len(free))>=start));return [s for s in np.split(idx,np.flatnonzero(np.diff(idx)!=1)+1) if len(s)>=5]
def fit(v,u,free,start):
    seg=segments(free,start)
    if not seg:return None
    # For each tau, simulate velocity as affine in initial activation for each valid segment.
    loss=np.zeros(len(TAUS));n=0
    last_b=None
    for ix in seg:
        i,j=int(ix[0]),int(ix[-1])+1
        a=ALPHA[:,None];c=np.zeros((len(TAUS),2));c_coef=np.ones(len(TAUS));vv=np.broadcast_to(v[i],(len(TAUS),2)).copy();coef=np.zeros(len(TAUS));pred=[];basis=[]
        for t in range(i,j):
            vv=RHO*(vv+DT/MASS*c);coef=RHO*(coef+DT/MASS*c_coef)
            pred.append(vv.copy());basis.append(coef.copy())
            c=a*c+(1-a)*u[t];c_coef=ALPHA*c_coef
        pred=np.stack(pred,axis=1);basis=np.stack(basis,axis=1);err=v[i+1:j+1][None]-pred
        init=(basis[:,:,None]*err).sum(1)/(np.square(basis).sum(1)[:,None]+1e-15)
        res=err-basis[:,:,None]*init[:,None]
        loss+=np.square(res).sum((1,2));n+=res.shape[1]*2
        last_b=(j,c+c_coef[:,None]*init)
    j,acts=last_b
    for t in range(j,len(u)):acts=ALPHA[:,None]*acts+(1-ALPHA[:,None])*u[t]
    # Relative profile likelihood. A fixed noise floor and temperature avoid degeneracy with approximate dynamics.
    sigma2=max(1e-10,np.min(loss)/max(n-2,1));weights=np.exp(-np.minimum((loss-loss.min())/(2*sigma2),700));weights/=weights.sum()
    return acts,weights
def nominal(u,tau=.1):
    a=np.exp(-DT/tau);act=np.zeros(2)
    for x in u:act=a*act+(1-a)*x
    return act
def hypothesis(method,v,u,free,truth_tau,truth_act,previous):
    if method=='oracle':return np.repeat(truth_tau,5),np.repeat(truth_act[None],5,axis=0),False
    if method=='fixed_nominal':return np.repeat(.1,5),np.repeat(nominal(u)[None],5,axis=0),False
    start=0 if method=='all_history' else max(0,len(u)-20)
    mask=np.ones_like(free) if method=='recent_unmasked' else free
    fit_result=fit(v,u,mask,start)
    if fit_result is None:
        if previous is None:
            return np.repeat(.1,5),np.repeat(nominal(u)[None],5,axis=0),True
        taus,acts,last=previous;acts=acts.copy();a=np.exp(-DT/taus)[:,None]
        for x in u[last:]:acts=a*acts+(1-a)*x
        return taus,acts,True
    acts,w=fit_result
    if method=='recent_ensemble':idx=np.searchsorted(np.cumsum(w),[.1,.3,.5,.7,.9]).clip(0,len(TAUS)-1)
    else:idx=np.repeat(np.argmax(w),5)
    return TAUS[idx],acts[idx],False
def branch(m,qpos,qvel,act,tau,ctrl,horizon):
    m.actuator_dynprm[:,0]=tau;d=mujoco.MjData(m);d.qpos[:]=qpos;d.qvel[:]=qvel;d.act[:]=act;d.ctrl[:]=ctrl;mujoco.mj_forward(m,d)
    for _ in range(horizon):mujoco.mj_step(m,d)
    return d.qpos[2:4].copy()
def execute(m,d,cmd,n,histv,histu,histfree,noise,rng,truth_tau):
    m.actuator_dynprm[:,0]=truth_tau
    for _ in range(n):
        before=contact(d);d.ctrl[:]=cmd;mujoco.mj_step(m,d)
        histv.append(d.qvel[:2].copy()+noise[len(histu)+1])
        histu.append(np.array(cmd));histfree.append(not(before or contact(d)))
def run():
    rng=np.random.default_rng(P['seed']);methods=P['methods'];goals=[];terminal=[];traj=[];actions=[];fallback=[];params=[];tar=[];aa=[];replan=[];errors=[]
    for i in range(P['contexts']):
        mass=rng.uniform(.16,.24);fric=rng.uniform(.48,.72);t0=rng.uniform(.06,.10);t1=rng.uniform(.14,.22);t2=rng.uniform(.04,.09)
        init=[rng.uniform(-.04,.04),rng.uniform(-.012,.012),rng.uniform(-.025,.025)]
        commands=rng.uniform([-2,-3],[5,3],size=(5,2));noise=rng.normal(0,1e-5,size=(161,2))
        offset=np.array([rng.choice([.035,.055,.075]),rng.choice([-.025,0,.025])])
        all_poses=[];all_ctrl=[];all_fb=[];all_taus=[];all_act=[];all_errors=[]
        for method in methods:
            m=model(mass,fric,t0);d=mujoco.MjData(m);d.qpos[1:4]=init;mujoco.mj_forward(m,d)
            v=[d.qvel[:2].copy()+noise[0]];u=[];free=[]
            for k in range(40):
                tau=t0 if k<24 else t1
                execute(m,d,commands[k//8],1,v,u,free,noise,rng,tau)
            goal=d.qpos[2:4].copy()+offset
            if method==methods[0]:goals.append(goal)
            else:assert np.array_equal(goal,goals[-1])
            poses=[d.qpos[2:4].copy()];chosen=[];fb=[];esttau=[];estact=[];err=[];prev=None
            for k in range(0,120,20):
                truetau=t1 if k<60 else t2
                taus,acts,flag=hypothesis(method,np.asarray(v),np.asarray(u),np.asarray(free),truetau,d.act.copy(),prev)
                prev=(taus.copy(),acts.copy(),len(u))
                qpos=d.qpos.copy();qvel=d.qvel.copy()
                # All methods use the same scenario count and candidate actions.
                pred=np.array([[branch(m,qpos,qvel,a,t,c,60) for t,a in zip(taus,acts)] for c in A])
                score=np.linalg.norm(pred-goal,axis=-1).mean(1)
                actid=int(score.argmin());chosen.append(actid);fb.append(flag);esttau.append(taus);estact.append(acts);err.append([float(abs(taus.mean()-truetau)),float(np.linalg.norm(acts.mean(0)-d.act))])
                execute(m,d,A[actid],20,v,u,free,noise,rng,truetau)
                poses.append(d.qpos[2:4].copy())
            all_poses.append(poses);all_ctrl.append(chosen);all_fb.append(fb);all_taus.append(esttau);all_act.append(estact);all_errors.append(err)
        traj.append(all_poses);actions.append(all_ctrl);fallback.append(all_fb);params.append([mass,fric,t0,t1,t2]);tar.append(all_taus);aa.append(all_act);errors.append(all_errors)
        if (i+1)%8==0:print('contexts',i+1,flush=True)
    tr=np.array(traj);g=np.array(goals);dist=1000*np.linalg.norm(tr-g[:,None,None],axis=-1);end=dist[:,:,-1];act_err=np.array(errors)
    summ={x:{'mean_terminal_mm':float(end[:,j].mean()),'success_10mm':float((end[:,j]<=10).mean()),'mean_replan_error_mm':float(dist[:,j,1:].mean()),'fallback_replans':int(np.sum(np.array(fallback)[:,j])),'mean_tau_error_s':float(act_err[:,j,:,0].mean()),'mean_activation_error_N':float(act_err[:,j,:,1].mean())} for j,x in enumerate(methods)}
    br=np.random.default_rng(4291).integers(0,len(end),(2000,len(end)))
    comparisons={}
    for j,meth in enumerate(methods[1:],1):
        diff=end[:,0]-end[:,j];comparisons[meth]={'fixed_minus_method_mm':float(diff.mean()),'paired_ci95_mm':np.quantile(diff[br].mean(1),[.025,.975]).tolist()}
    out={'contexts':len(end),'methods':summ,'comparison_to_fixed':comparisons,'planning_rollouts':len(end)*len(methods)*6*5*5,'mujoco':mujoco.__version__}
    np.savez_compressed(R/'results/closed_loop.npz',trajectory_xy=tr,goals_xy=g,actions=actions,params=params,fallback=fallback,tau_hypotheses=tar,activation_hypotheses=aa,estimation_errors=errors,distances_mm=dist)
    (R/'results/closed_loop.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':run()
