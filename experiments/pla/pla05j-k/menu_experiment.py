import json,pathlib,numpy as np,mujoco
from base_native import model,A
from closed_loop import execute,hypothesis
R=pathlib.Path(__file__).resolve().parent;P=json.loads((R/'menu_protocol.json').read_text())
def normalize(v,amp=4.5):
 n=np.linalg.norm(v);return amp*v/max(n,1e-9)
def rotate(v,angle):
 c,s=np.cos(angle),np.sin(angle);return np.array([[c,-s],[s,c]])@v
def menu(qpos,goal,diverse):
 const=np.repeat(A[:,None],3,axis=1)
 if not diverse:return np.repeat(const,5,axis=0)
 obj=qpos[2:4];pusher=np.array([qpos[0]-.15,qpos[1]])
 direc=normalize(goal-obj,1);behind=obj-.085*direc;approach=normalize(behind-pusher);push=4.5*direc
 rows=list(const)
 for theta in np.arange(8)*np.pi/4:
  c=4*np.array([np.cos(theta),np.sin(theta)]);rows.append(np.repeat(c[None],3,axis=0))
 for angle in [-np.pi/5,0,np.pi/5]:
  pp=rotate(push,angle)
  rows.append(np.stack([approach,pp,pp]));rows.append(np.stack([approach,pp,np.zeros(2)]))
  rows.append(np.stack([pp,pp,np.zeros(2)]));rows.append(np.stack([pp,np.zeros(2),np.zeros(2)]))
 assert len(rows)==25
 return np.array(rows)
def rollout(m,qpos,qvel,act,tau,seq):
 m.actuator_dynprm[:,0]=tau;d=mujoco.MjData(m);d.qpos[:]=qpos;d.qvel[:]=qvel;d.act[:]=act;mujoco.mj_forward(m,d)
 for cmd in seq:
  d.ctrl[:]=cmd
  for _ in range(20):mujoco.mj_step(m,d)
 return d.qpos[2:4].copy()
def run():
 rng=np.random.default_rng(P['seed']);methods=P['methods'];alltraj=[];allc=[];allg=[];pars=[];index=[];budget=0
 for i in range(P['contexts']):
  mass=rng.uniform(.16,.24);fric=rng.uniform(.48,.72);t0=rng.uniform(.06,.10);t1=rng.uniform(.14,.22);t2=rng.uniform(.04,.09);init=[rng.uniform(-.04,.04),rng.uniform(-.012,.012),rng.uniform(-.025,.025)];cmds=rng.uniform([-2,-3],[5,3],size=(5,2));noise=rng.normal(0,1e-5,size=(161,2));offset=np.array([rng.choice([.035,.055,.075]),rng.choice([-.025,0,.025])]);poses=[];choices=[];allidx=[]
  for method in methods:
   m=model(mass,fric,t0);d=mujoco.MjData(m);d.qpos[1:4]=init;mujoco.mj_forward(m,d);v=[d.qvel[:2].copy()+noise[0]];u=[];free=[]
   for k in range(40):execute(m,d,cmds[k//8],1,v,u,free,noise,rng,t0 if k<24 else t1)
   goal=d.qpos[2:4].copy()+offset
   if method==methods[0]:allg.append(goal.copy())
   else:assert np.array_equal(goal,allg[-1])
   tr=[d.qpos[2:4].copy()];controls=[];idxs=[];prev=None
   for k in range(0,120,20):
    tt=t1 if k<60 else t2
    mode='fixed_nominal' if method.startswith('fixed') else 'oracle' if method.startswith('oracle') else 'recent_contact_free'
    taus,acts,_=hypothesis(mode,np.asarray(v),np.asarray(u),np.asarray(free),tt,d.act.copy(),prev);prev=(taus.copy(),acts.copy(),len(u))
    cand=menu(d.qpos,goal,method.endswith('diverse'));p=d.qpos.copy();vv=d.qvel.copy()
    pred=np.stack([rollout(m,p,vv,acts[0],taus[0],c) for c in cand]);budget+=len(cand)
    kbest=int(np.linalg.norm(pred-goal,axis=1).argmin());idxs.append(kbest);controls.append(cand[kbest,0]);execute(m,d,cand[kbest,0],20,v,u,free,noise,rng,tt);tr.append(d.qpos[2:4].copy())
   poses.append(tr);choices.append(controls);allidx.append(idxs)
  alltraj.append(poses);allc.append(choices);index.append(allidx);pars.append([mass,fric,t0,t1,t2])
  if (i+1)%8==0:print('contexts',i+1,flush=True)
 q=np.array(alltraj);g=np.array(allg);dist=np.linalg.norm(q-g[:,None,None],axis=-1)*1000;end=dist[:,:,-1];br=np.random.default_rng(689).integers(0,len(q),(2000,len(q)))
 metrics={m:{'mean_terminal_mm':float(end[:,j].mean()),'success_10mm':float((end[:,j]<=10).mean()),'mean_replan_mm':float(dist[:,j,1:].mean())} for j,m in enumerate(methods)}
 comps={}
 for a,b in [(0,1),(0,2),(0,3),(2,3),(2,4)]:
  diff=end[:,a]-end[:,b];comps[methods[a]+'_minus_'+methods[b]]={'mean_mm':float(diff.mean()),'ci95_mm':np.quantile(diff[br].mean(1),[.025,.975]).tolist()}
 np.savez_compressed(R/'results/menu.npz',trajectory_xy=q,goals_xy=g,actions=allc,selected_indexes=index,params=pars,distances_mm=dist)
 out={'contexts':len(q),'budget_rollouts':budget,'methods':metrics,'paired':comps};(R/'results/menu.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':run()
