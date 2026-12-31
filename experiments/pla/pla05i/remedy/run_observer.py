import json,pathlib,numpy as np,mujoco
from base_native import model,get,set_,A,OFF,H,STATE
R=pathlib.Path(__file__).resolve().parent
P=json.loads((R/'observer_protocol.json').read_text());DT=.004;M=.4;D=4.
def estimate(v,u,free,start):
    # Force across implicit damping update; estimate c_k from observable state.
    c=M*np.diff(v,axis=0)/DT+D*v[1:]
    # c_(k+1) - u_k = a*(c_k-u_k); use only adjacent contact-free intervals.
    ok=free[:-1]&free[1:]; ok[:start]=False
    x=(c[:-1]-u[:-1])[ok];y=(c[1:]-u[:-1])[ok]
    if len(x)<2 or (x*x).sum()<1e-8:return None,None
    a=float(np.clip((x*y).sum()/(x*x).sum(),np.exp(-DT/.02),np.exp(-DT/.6)))
    last=np.where(free)[0][-1];z=c[last].copy()
    for j in range(last,len(u)):z=a*z+(1-a)*u[j]
    return z,a
def roll(m,d,s,a0):
    out=[]
    for u in A:
        set_(m,d,s);d.act[:]=a0;mujoco.mj_forward(m,d)
        for _ in range(120):
            d.ctrl[:]=u;mujoco.mj_step(m,d)
        out.append(d.qpos[2:4].copy())
    return np.array(out)
def main():
 rng=np.random.default_rng(P['seed']);q=[];act_err=[];states=[];fallback=[];pars=[];ee=[];vel_hist=[];ctrl_hist=[];contact=[];a_est=[]
 for i in range(P['contexts']):
    mass=rng.uniform(*P['mass']);fric=rng.uniform(*P['friction']);t0=rng.uniform(*P['tau_before']);t1=rng.uniform(*P['tau_after'])
    m=model(mass,fric,t0);d=mujoco.MjData(m);d.qpos[1]=rng.uniform(-.04,.04);d.qpos[2]=rng.uniform(-.012,.012);d.qpos[3]=rng.uniform(-.025,.025);mujoco.mj_forward(m,d)
    v=[d.qvel[:2].copy()];u=[];free=[]
    for j in range(P['history_steps']):
        if j==P['switch_step']:m.actuator_dynprm[:,0]=t1
        if j%8==0:cmd=rng.uniform([-2,-3],[5,3])
        d.ctrl[:]=cmd;u.append(cmd.copy())
        # Pusher geom name is unnamed geom ID 1, object geom ID 2.
        touch_before=any({int(c.geom1),int(c.geom2)}=={1,2} for c in d.contact)
        mujoco.mj_step(m,d);touch_after=any({int(c.geom1),int(c.geom2)}=={1,2} for c in d.contact)
        free.append(not(touch_before or touch_after));v.append(d.qvel[:2].copy())
    s=get(m,d);true=d.act.copy();u=np.array(u);v=np.array(v);free=np.array(free)
    nominal=np.zeros(2);a=np.exp(-DT/.10)
    for cmd in u: nominal=a*nominal+(1-a)*cmd
    allz,aa=estimate(v,u,free,0); recent,ar=estimate(v,u,free,P['switch_step']+1)
    used=recent is None
    if allz is None:allz=nominal
    if recent is None:recent=nominal
    methods=[np.zeros(2),u[-1],nominal,allz,recent,true]
    ends=np.stack([roll(m,d,s,z) for z in methods]);q.append(ends);act_err.append([np.linalg.norm(z-true) for z in methods]);set_(m,d,s);states.append(d.qpos[2:4].copy());pars.append([mass,fric,t0,t1]);fallback.append(used);vel_hist.append(v);ctrl_hist.append(u);contact.append(free);a_est.append([aa if aa is not None else np.nan, ar if ar is not None else np.nan])
 q=np.array(q);goals=np.array(states)[:,None,:]+OFF;cost=np.linalg.norm(q[:,:,:,None,:]-goals[:,None,None,:,:],axis=-1)*1e3
 oracle=cost[:,-1];sel=cost.argmin(2);reg=np.take_along_axis(oracle[:,None,:,:],sel[:,:,None,:],axis=2)[:,:,0,:]-oracle.min(axis=1)[:,None,:]
 names=P['methods'];summary={name:{'mean_act_error_N':float(np.mean(np.array(act_err)[:,j])),'mean_regret_mm':float(reg[:,j].mean()),'failures':int((reg[:,j]>.5).sum()),'queries':int(reg[:,j].size)} for j,name in enumerate(names)}
 rng=np.random.default_rng(912);b=rng.integers(0,len(reg),(2000,len(reg)));diff=(reg[:,2].mean(1)-reg[:,4].mean(1));summary['nominal_minus_observer_regret_delta_mm']={'mean':float(diff.mean()),'ci95':np.quantile(diff[b].mean(1),[.025,.975]).tolist()};summary['fallback_contexts']=int(sum(fallback));summary['scope']=P['evaluation']
 np.savez_compressed(R/'results/observer.npz',endpoints=q,goals=goals,regret_mm=reg,activation_error_N=act_err,params=pars,velocity=vel_hist,controls=ctrl_hist,contact_free=contact,alpha_estimates=a_est,fallback=fallback)
 (R/'results/summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
