import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,hashlib,time, pathlib, itertools, importlib.metadata as im
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
from dm_control import suite
import mujoco
import base
P=pathlib.Path(__file__).resolve().parent
CONDITIONS={'nominal':(1.,1.),'damping':(2.,1.),'compound':(2.5,1.6),'harder':(3.5,2.2)}
ARMS=('learned_endpoint','learned_hold','learned_joint','aligned_joint','crossed_joint','classical_joint')
SEEDS={'dev':range(53100,53104),'test':range(53200,53224)}
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def make(seed,cond):
    e=suite.load('reacher','hard',task_kwargs={'random':int(seed)})
    d,m=CONDITIONS[cond]
    e.physics.model.dof_damping[:]*=d
    e.physics.model.body_mass[1:]*=m
    e.physics.model.body_inertia[1:]*=m
    mujoco.mj_setConst(e.physics.model.ptr,e.physics.data.ptr)
    return e,e.reset()
def wrap(q):return (q+np.pi)%(2*np.pi)-np.pi
def feat(s,u):
    v=s[:,2:]/5
    a,b=v.T; c,d=u.T; q=s[:,1]
    core=np.stack([np.ones(len(s)),a,b,c,d,a*a,b*b,a*b,a*c,a*d,b*c,b*d,c*d,c*c,d*d],1)
    trig=np.stack([np.cos(q),np.sin(q),np.cos(2*q),np.sin(2*q)],1)
    return np.concatenate([core,(core[:,:,None]*trig[:,None,:]).reshape(len(s),-1)],1)
def reduced(s,u):
    return np.column_stack([np.ones(len(s)),s[:,2:]/5,u,np.sin(s[:,1]),np.cos(s[:,1])])
def delta(x,y):return np.column_stack([wrap(y[:,:2]-x[:,:2]),y[:,2:]-x[:,2:]])
def train():
    xs=[];us=[];ys=[]
    for seed in range(53000,53096):
      e,ts=make(seed,'nominal');rng=np.random.default_rng(seed+100000);a=np.zeros(2);x=[];u=[]
      x.append(base.vec(ts)[:4])
      for j in range(100):
        if j%4==0:a=rng.uniform(-1,1,2)
        cmd=np.clip((a*.78+rng.uniform(-.22,.22,2)),-1,1)
        ts=e.step(cmd);x.append(base.vec(ts)[:4]);u.append(cmd)
      x=np.array(x);u=np.array(u);xs.append(x[:-1]);ys.append(x[1:]);us.append(u)
    X=np.concatenate(xs);Y=np.concatenate(ys);U=np.concatenate(us);assert np.isfinite(X).all()
    f=feat(X,U); target=delta(X,Y)
    coef=np.linalg.solve(f.T@f+len(f)*.0001*np.eye(f.shape[1]),f.T@target)
    # training only; test data never used for learning
    np.savez_compressed(P/'training.npz',x=X,u=U,y=Y,seed=np.repeat(np.arange(53000,53096),100))
    np.save(P/'weights.npy',coef)
    m={'training_transitions':len(X),'training_rmse':np.sqrt(np.mean((f@coef-target)**2,0)).tolist(),'weights_sha256':sha(P/'weights.npy'),'data_sha256':sha(P/'training.npz')}
    (P/'training_receipt.json').write_text(json.dumps(m,indent=2)+'\n');print(m,flush=True)
def residual(obs,actions,w,crossed):
    n=min(len(actions),24)
    if n<8:return np.zeros((7,4))
    x=np.array(obs)[-n-1:-1,:4];y=np.array(obs)[-n:,:4];u=np.array(actions)[-n:]
    res=delta(x,y)-feat(x,u)@w
    if crossed:res=np.roll(res,n//2,axis=0)
    f=reduced(x,u)
    return np.linalg.solve(f.T@f+.5*np.eye(f.shape[1]),f.T@res)
def pred(obs,actions,w,arm,model,data):
    x=np.array(obs[-1])
    if arm=='classical_joint':return base.predict(x,model,data)
    c=residual(obs,actions,w,arm=='crossed_joint') if arm in ('aligned_joint','crossed_joint') else None
    s=np.tile(x[:4],(len(base.MENU),1));goal=base.finger(x[:2])+x[4:]
    errors=[]
    for k in range(base.MENU.shape[1]):
       u=base.MENU[:,k];dv=feat(s,u)@w
       if c is not None:dv+=reduced(s,u)@c
       # same bounded numerical extrapolation rule for all learned arms
       s=s+np.clip(dv,[-.8,-.8,-15,-15],[.8,.8,15,15]);s[:,2:]=np.clip(s[:,2:],-50,50)
       if k in (3,11):errors.append(np.linalg.norm(base.finger(s[:,:2])-goal,axis=-1))
    return np.stack([errors[0],errors[1],.5*(errors[0]+errors[1])],axis=-1)
def method_index(arm,k):return 1 if k==44 else {'learned_endpoint':0,'learned_hold':1}.get(arm,2)
def episode(seed,cond,arm,w,model,data):
    e,ts=make(seed,cond)
    obs=[base.vec(ts)];integ=[base.integration(e)];reward=[np.nan];actions=[];choices=[];scores=[]
    def step(a):
      nonlocal ts
      ts=e.step(a);obs.append(base.vec(ts));integ.append(base.integration(e));reward.append(ts.reward);actions.append(a.copy());assert not ts.last()
    start=time.perf_counter()
    for k in range(45):
      s=pred(obs,actions,w,arm,model,data);assert np.isfinite(s).all()
      i=int(np.argmin(s[:,method_index(arm,k)]));choices.append(i);scores.append(s)
      for a in base.MENU[i,:4 if k==44 else 2]:step(a)
    for _ in range(8):step(np.zeros(2))
    wall=time.perf_counter()-start
    assert len(actions)==100
    return dict(obs=np.array(obs),integration=np.array(integ),reward=np.array(reward),actions=np.array(actions),choices=np.array(choices),scores=np.array(scores),query_count=45*169*12,wall_seconds=wall)
def verify(seed,cond,arm,a,w,model,data):
    e,ts=make(seed,cond);np.testing.assert_array_equal(base.vec(ts),a['obs'][0]);np.testing.assert_array_equal(base.integration(e),a['integration'][0])
    for i,u in enumerate(a['actions']):
      ts=e.step(u);np.testing.assert_array_equal(base.vec(ts),a['obs'][i+1]);np.testing.assert_array_equal(base.integration(e),a['integration'][i+1]);assert ts.reward==a['reward'][i+1]
    for k,i in enumerate(a['choices']):
      j=2*k;v=pred(a['obs'][:j+1],a['actions'][:j],w,arm,model,data)
      np.testing.assert_array_equal(v,a['scores'][k]);assert i==np.argmin(v[:,method_index(arm,k)])
      np.testing.assert_array_equal(a['actions'][j:j+(4 if k==44 else 2)],base.MENU[i,:(4 if k==44 else 2)])
    np.testing.assert_array_equal(a['actions'][-8:],np.zeros((8,2)))
def job(arg):
    split,seed,cond=arg;out=P/split;out.mkdir(exist_ok=True)
    w=np.load(P/'weights.npy');e,_=make(912,'nominal');model=e.physics.model.ptr;data=mujoco.MjData(model)
    rows=[]
    for arm in ARMS:
       path=out/f'{seed}_{cond}_{arm}.npz'
       if path.exists():
         with np.load(path) as ff:a=dict(ff)
       else:
         a=episode(seed,cond,arm,w,model,data);np.savez_compressed(path,**a)
       verify(seed,cond,arm,a,w,model,data)
       rows.append(dict(seed=seed,condition=cond,arm=arm,file=path.name,sha256=sha(path),wall_seconds=float(a['wall_seconds']),**base.metrics(a)))
    print(split,seed,cond,'verified',len(rows),flush=True)
    return rows
def run(split,workers):
    args=[(split,s,c) for s in SEEDS[split] for c in CONDITIONS]
    with ProcessPoolExecutor(max_workers=workers) as pool:rows=[r for group in pool.map(job,args) for r in group]
    results={}
    metrics=list(base.metrics(np.load(P/split/rows[0]['file'])))
    for cond in CONDITIONS:
      g={a:sorted([r for r in rows if r['condition']==cond and r['arm']==a],key=lambda r:r['seed']) for a in ARMS}
      results[cond]={a:{k:float(np.mean([r[k] for r in g[a]])) for k in metrics+['wall_seconds']} for a in ARMS}
      pairs=[('learned_joint','learned_endpoint'),('learned_joint','learned_hold'),('aligned_joint','learned_joint'),('aligned_joint','crossed_joint'),('aligned_joint','classical_joint')]
      results[cond]['paired']={f'{a}-{b}':{k:base.ci(np.array([r[k] for r in g[a]])-np.array([r[k] for r in g[b]])) for k in metrics} for a,b in pairs}
    receipt=dict(protocol_sha256=sha(P/'protocol.json'),code_sha256=sha(__file__),base_sha256=sha(P/'base.py'),weights_sha256=sha(P/'weights.npy'),versions={x:im.version(x) for x in ['dm_control','mujoco','numpy','scipy']},split=split,contexts=len(SEEDS[split]),episodes=len(rows),native_controls=len(rows)*100,independent_replay_controls=len(rows)*100,all_candidate_scores_recomputed_exact=True,results=results,rows=rows)
    (P/split/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='rows'},indent=2),flush=True)
if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','dev','test']);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
  if a.stage=='train':train()
  else:run(a.stage,a.workers)
