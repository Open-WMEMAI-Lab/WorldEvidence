"""Evaluate prespecified sequential goals in the Fetch simulator."""
import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import numpy as np

TASKS=('FetchPush-v4','FetchSlide-v4')
MODES=('random','reactive','greedy','lookahead','guarded')
DESIGN={'train':(3100000,128),'validation':(3200000,32),'id':(3300000,16),'joint':(3400000,16),'joint_delay':(3500000,16)}
BLOCK=56; ATTEMPTS=3; GOALS=3; TRAIN_BLOCKS=4; TOL=.035
PACKAGES={'numpy':'1.26.4','gymnasium':'1.2.0','gymnasium-robotics':'1.4.0','mujoco':'3.2.7'}
SEEDS=(11,22,33)

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):return json.loads(p.read_text())

def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)

def save(p,**d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**d)
    os.replace(t,p)

def rng(seed,tag):return np.random.default_rng(np.random.SeedSequence([20261129,int(seed),int(tag)]))

def hidden(seed,split):
    g=rng(seed,1);r=((.75,1.5),(.35,.85),(0,.004)) if split in ('train','validation','id') else ((2.25,3.25),(.10,.22),(.008,.016) if split=='joint_delay' else (0,.004))
    return np.array([*(g.uniform(*v) for v in r),2 if split=='joint_delay' else 0])

def plan(g,n):
    a=g.uniform(-np.pi,np.pi,n);return np.column_stack((np.cos(a),np.sin(a),g.uniform(.015,.16,n),g.uniform(.15,.95,n)))

def reactive(x,goal):
    v=goal-x[3:5];d=np.linalg.norm(v)
    return np.zeros(4) if d<.015 else np.r_[v/d,np.clip(d,.015,.16),.5]

def candidates(x,goal,seed,tag,n):return np.vstack((reactive(x,goal),np.zeros(4),plan(rng(seed,tag),n-2)))

def goals_for(x,center,size,seed):
    g=rng(seed,2);lo=center-size+.045;hi=center+size-.045
    origin=x[3:5]
    for _ in range(128):
        pts=[origin]
        for i in range(GOALS):
            for j in range(128):
                angle=g.uniform(-np.pi,np.pi);radius=g.uniform(.075,.095)
                target=pts[-1]+radius*np.array([np.cos(angle),np.sin(angle)])
                if np.all((target>=lo)&(target<=hi)) and all(np.linalg.norm(target-q)>.07 for q in pts):
                    pts.append(target);break
            else:break
        if len(pts)==GOALS+1:return np.stack(pts[1:])
    raise RuntimeError('No nontrivial ordered goal sequence in table bounds')

def measured(raw,noise):
    x=raw.copy();x[:6]+=noise;x[6:9]=x[3:6]-x[:3];return x

def features(x,p,model):
    z=np.column_stack((x,p/np.array([1,1,.16,1])));z=np.clip((z-model['mu'])/model['sd'],-15,15)
    return np.column_stack((np.ones(len(z)),z,np.sqrt(2/128)*np.cos(z@model['w']+model['b'])))

def prediction(models,x,p):
    x=np.broadcast_to(x,(len(p),len(x))) if x.ndim==1 else x
    y=np.mean([features(x,p,m)@m['beta'] for m in models],axis=0)
    return x+y[:,:-1],np.clip(y[:,-1],0,1)

def fit_one(x,p,y,ok,vx,vp,vy,vok,seed):
    z=np.column_stack((x,p/np.array([1,1,.16,1])));g=np.random.default_rng(seed)
    m=dict(mu=z.mean(0),sd=np.maximum(z.std(0),1e-6),w=g.normal(size=(z.shape[1],128))/np.sqrt(z.shape[1]),b=g.uniform(0,2*np.pi,128))
    a=features(x,p,m);v=features(vx,vp,m);target=np.column_stack((y-x,ok));reg=np.eye(a.shape[1]);reg[0,0]=0;best=None
    for lam in (.01,.1,1.):
        beta=np.linalg.solve(a.T@a/len(a)+lam*reg,a.T@target/len(a));pred=v@beta
        loss=float(np.linalg.norm(vx[:,3:6]+pred[:,3:6]-vy[:,3:6],axis=1).mean()+.02*np.mean((np.clip(pred[:,-1],0,1)-vok)**2))
        if best is None or loss<best[0]:best=(loss,lam,beta)
    return dict(**m,beta=best[2],validation_loss=np.array(best[0]),penalty=np.array(best[1]))

def choose(mode,x,goals,stage,seed,block,models,margin):
    goal=goals[stage];tag=100+100*block
    if mode=='behavior':
        g=rng(seed,tag);u=g.random();return np.zeros(4) if u<.1 else reactive(x,goal) if u<.6 else plan(g,1)[0]
    if mode=='reactive':return reactive(x,goal)
    if mode=='random':return plan(rng(seed,tag),1)[0]
    def cost(state,support,g):return np.linalg.norm(state[:,3:5]-g,axis=1)+.15*(1-support)
    if mode in ('greedy','guarded'):
        p=candidates(x,goal,seed,tag,72);y,s=prediction(models,x,p);c=cost(y,s,goal);i=int(c.argmin())
        if mode=='guarded' and (s[i]<.5 or np.linalg.norm(y[0,3:5]-goal)-np.linalg.norm(y[i,3:5]-goal)<=2*margin):i=0
        return p[i]
    require(mode=='lookahead','Unknown controller');p=candidates(x,goal,seed,tag,8);y,s=prediction(models,x,p);scores=[]
    for i in range(len(p)):
        advanced=np.linalg.norm(y[i,3:5]-goal)<=TOL and s[i]>=.5
        next_stage=min(stage+int(advanced),len(goals)-1);g=goals[next_stage]
        p2=candidates(y[i],g,seed,tag+i+1,8);z,s2=prediction(models,y[i],p2)
        scores.append(float((0. if advanced and stage==len(goals)-1 else cost(z,s2,g).min())-.12*advanced+.15*(1-s[i])))
    return p[int(np.argmin(scores))]

def rollout(task,split,seed,mode,models=None,margin=0.):
    import gymnasium as gym
    import mujoco
    from .continuous import World,q,integration_state
    from .calibrate import action
    mass,friction,sigma,lag=hidden(seed,split);lag=int(lag);w=World(task,mass,friction);renderer=None
    train=mode=='behavior';limit=TRAIN_BLOCKS if train else GOALS*ATTEMPTS
    try:
        require(isinstance(w.env,gym.wrappers.TimeLimit),'Unexpected TimeLimit wrapper');w.env._max_episode_steps=limit*BLOCK+1
        obs,_=w.env.reset(seed=seed);raw=[np.asarray(obs['observation'],float).copy()];require(raw[0].shape==(25,),'Unexpected official observation schema')
        center=w.d.geom_xpos[w.table,:2].copy();size=w.m.geom_size[w.table,:2].copy();goals=goals_for(raw[0],center,size,seed)
        noise=rng(seed,3).normal(0,sigma,(limit*BLOCK+1,6));meas=[measured(raw[0],noise[0])];cmd=[];applied=[];plans=[];stages=[];support=[];contacts=[];times=[float(w.d.time)];rgb=[];frame_steps=[];states=[]
        if not train:
            renderer=mujoco.Renderer(w.m,height=160,width=160);camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.lookat[:]=[*center,.62];camera.distance=2.1 if task=='FetchSlide-v4' else 1.5;camera.azimuth=135;camera.elevation=-35
            marker=mujoco.mj_name2id(w.m,mujoco.mjtObj.mjOBJ_SITE,'target0')
            if marker>=0:w.m.site_rgba[marker,3]=0
        def frame():
            states.append(integration_state(w))
            if renderer is not None:
                renderer.update_scene(w.d,camera=camera);im=renderer.render().copy();require(im.shape==(160,160,3) and im.dtype==np.uint8 and np.ptp(im)>0,'Invalid RGB');rgb.append(im);frame_steps.append(len(applied))
        frame();stage=0;attempts=0;completed=0
        for block in range(limit):
            if train:stage=block%GOALS
            stages.append(stage);p=choose(mode,meas[-1],goals,stage,seed,block,models,margin);plans.append(p);anchor=q(meas[-1][:6])
            for t in range(BLOCK):
                c=action(p,t,anchor,q(meas[-1][:6]));cmd.append(np.array(c,copy=True));a=cmd[-lag-1] if len(cmd)>lag else np.zeros(4);applied.append(a.copy())
                ob,_,term,trunc,_=w.env.step(a);require(not term and not trunc,'Premature simulator episode end')
                raw.append(np.asarray(ob['observation'],float).copy());meas.append(measured(raw[-1],noise[len(raw)-1]));times.append(float(w.d.time))
                if len(applied)%8==0:frame()
            contact,f=w.contact();contacts.append(contact);support.append(w.support(raw[-1][:6]))
            if contact:np.testing.assert_allclose(f,friction,atol=1e-6)
            if not train:
                attempts+=1
                if support[-1] and np.linalg.norm(raw[-1][3:5]-goals[stage])<=TOL:
                    completed+=1;stage+=1;attempts=0
                    if stage==GOALS:break
                elif attempts==ATTEMPTS:break
        d=dict(raw=np.stack(raw),measured=np.stack(meas),commands=np.stack(cmd),actions=np.stack(applied),plans=np.stack(plans),stages=np.array(stages),support=np.array(support),contacts=np.array(contacts),time=np.array(times),params=np.array([mass,friction,sigma,lag]),goals=goals,center=center,size=size,completed=np.array(completed),rgb=np.asarray(rgb,dtype=np.uint8).reshape(-1,160,160,3),frame_steps=np.array(frame_steps,dtype=int),states=np.stack(states))
        audit_row(d,task,split,seed,mode,models,margin);return d
    finally:
        if renderer is not None:renderer.close()
        w.close()

def audit_row(d,task,split,seed,mode,models=None,margin=0.):
    from .continuous import q
    from .calibrate import action
    train=mode=='behavior';n=len(d['plans']);N=n*BLOCK;lag=int(d['params'][-1]);require(1<=n<=(TRAIN_BLOCKS if train else GOALS*ATTEMPTS),'Invalid horizon')
    require(d['raw'].shape==d['measured'].shape==(N+1,25) and d['actions'].shape==d['commands'].shape==(N,4),'Wrong trace shapes')
    require(all(np.isfinite(v).all() for v in d.values()),'Nonfinite trace');np.testing.assert_array_equal(d['params'],hidden(seed,split));np.testing.assert_array_equal(d['goals'],goals_for(d['raw'][0],d['center'],d['size'],seed))
    noise=rng(seed,3).normal(0,d['params'][2],((TRAIN_BLOCKS if train else GOALS*ATTEMPTS)*BLOCK+1,6))[:N+1];np.testing.assert_allclose(d['measured'],np.stack([measured(x,z) for x,z in zip(d['raw'],noise)]),atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.diff(d['time']),.04,atol=1e-9,rtol=0);expected=np.concatenate((np.zeros((lag,4)),d['commands']),axis=0)[:N];np.testing.assert_array_equal(d['actions'],expected)
    pos=d['raw'][BLOCK::BLOCK,3:5];support=d['contacts']&np.all(abs(pos-d['center'])<=d['size'],axis=1);np.testing.assert_array_equal(d['support'],support)
    stage=attempt=0
    for b in range(n):
        if train:stage=b%GOALS
        require(int(d['stages'][b])==stage,'Stage transition mismatch');i=b*BLOCK;anchor=q(d['measured'][i,:6]);p=choose(mode,d['measured'][i],d['goals'],stage,seed,b,models,margin);np.testing.assert_allclose(d['plans'][b],p,atol=1e-10,rtol=0)
        for t in range(BLOCK):np.testing.assert_allclose(d['commands'][i+t],action(p,t,anchor,q(d['measured'][i+t,:6])),atol=1e-10,rtol=0)
        if not train:
            attempt+=1
            if support[b] and np.linalg.norm(pos[b]-d['goals'][stage])<=TOL:stage+=1;attempt=0
            if stage==GOALS or attempt==ATTEMPTS:require(b==n-1,'Incorrect stopping rule')
    require(train and n==TRAIN_BLOCKS and int(d['completed'])==0 or not train and int(d['completed'])==stage and (stage==GOALS or attempt==ATTEMPTS),'Incomplete trajectory')
    require(d['states'].ndim==2 and len(d['states'])==N//8+1,'Integration state coverage mismatch')
    require(d['rgb'].dtype==np.uint8 and d['rgb'].shape==((0 if train else N//8+1),160,160,3),'RGB coverage mismatch');np.testing.assert_array_equal(d['frame_steps'],np.array([],int) if train else np.arange(0,N+1,8))

def jobs(root,train):
    for ti,task in enumerate(TASKS):
        for split,(start,n) in DESIGN.items():
            if (split in ('train','validation'))!=train:continue
            for seed in range(start+ti*10000,start+ti*10000+n):
                for mode in (('behavior',) if train else MODES):yield task,split,seed,mode,root/task/split/f'{seed}-{mode}.npz'

def checked(p):
    require(sha(p)==read(p.with_suffix('.json'))['sha256'],'Changed shard '+str(p))
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def valid(p):return p.is_file() and p.with_suffix('.json').is_file() and sha(p)==read(p.with_suffix('.json'))['sha256']

def contract(root):
    actual={k:md.version(k) for k in PACKAGES};require(actual==PACKAGES,'Physics version mismatch '+str(actual))
    c=json.loads(json.dumps(dict(protocol='sequential-fetch-v13',packages=actual,code={n:sha(Path(__file__).with_name(n)) for n in ('sequential_v13.py','continuous.py','calibrate.py','protocol.py')},tasks=TASKS,modes=MODES,design=DESIGN,block=BLOCK,attempts=ATTEMPTS,goals=GOALS,threshold=TOL,train_blocks=TRAIN_BLOCKS,seeds=SEEDS,primary='paired joint_delay full completion guarded minus greedy; lookahead minus greedy secondary; descriptive only')))
    p=root/'contract.json';require(not p.exists() or read(p)==c,'Changed protocol');
    if not p.exists():write(p,c)

def data_for(root,task,split,parity=None):
    rows=[]
    for t,s,seed,mode,p in jobs(root,True):
        if (t,s)!=(task,split) or parity is not None and seed%2!=parity:continue
        d=checked(p);rows.append((d['measured'][:-1:BLOCK],d['plans'],d['raw'][BLOCK::BLOCK],d['support']))
    require(rows,'Empty source split');return tuple(np.concatenate(x) for x in zip(*rows))

def models_for(root,task):
    dest=root/task/'models';m=read(dest/'complete.json');require(m['contract_sha']==sha(root/'contract.json'),'Wrong fitted protocol')
    for n,h in m['inputs'].items():require(sha(root/n)==h,'Changed fit input')
    models=[]
    for seed in SEEDS:
        p=dest/f'{seed}.npz';require(sha(p)==m['models'][str(seed)],'Changed fitted model')
        with np.load(p,allow_pickle=False) as z:models.append({k:z[k] for k in z.files})
    return models,m['margin_m']

def fit_all(root):
    for task in TASKS:
        dest=root/task/'models';mark=dest/'complete.json'
        if mark.exists():models_for(root,task);continue
        require(not any(p.exists() for t,s,i,m,p in jobs(root,False) if t==task),'Refuse fit after test execution')
        x,p,y,ok=data_for(root,task,'train');vx,vp,vy,vok=data_for(root,task,'validation',0);cx,cp,cy,cok=data_for(root,task,'validation',1)
        models=[fit_one(x,p,y,ok,vx,vp,vy,vok,seed) for seed in SEEDS]
        for seed,m in zip(SEEDS,models):save(dest/f'{seed}.npz',**m)
        pred,_=prediction(models,cx,cp);margin=float(np.quantile(np.linalg.norm(pred[:,3:6]-cy[:,3:6],axis=1).astype(float),.95))
        write(mark,dict(contract_sha=sha(root/'contract.json'),models={str(seed):sha(dest/f'{seed}.npz') for seed in SEEDS},inputs={str(p.relative_to(root)):sha(p) for t,s,seed,mode,p in jobs(root,True) if t==task},margin_m=margin,calibration_rows=len(cx)))

def execute(root,train,limit):
    cache={} if train else {task:models_for(root,task) for task in TASKS};done=0
    for task,split,seed,mode,p in jobs(root,train):
        if valid(p):continue
        if done>=limit:return
        models,margin=cache.get(task,(None,0.));d=rollout(task,split,seed,mode,models,margin);save(p,**d);write(p.with_suffix('.json'),dict(sha256=sha(p),contract_sha=sha(root/'contract.json'),seed=seed,mode=mode));done+=1;print(task,split,seed,mode,flush=True)
    write(root/('collect-complete.json' if train else 'test-complete.json'),dict(contract_sha=sha(root/'contract.json'),episodes=sum(1 for _ in jobs(root,train))))

def audit(root):
    cache={t:models_for(root,t) for t in TASKS};records=[];initial={};totals={}
    for train in (True,False):
        for task,split,seed,mode,p in jobs(root,train):
            require(read(p.with_suffix('.json'))['contract_sha']==sha(root/'contract.json'),'Shard contract mismatch');d=checked(p);models,margin=cache[task] if not train else (None,0.);audit_row(d,task,split,seed,mode,models,margin)
            if train:continue
            k=(task,split,seed);v=(d['raw'][0],d['goals'],d['params'],d['states'][0]);old=initial.setdefault(k,v)
            for a,b in zip(old,v):np.testing.assert_array_equal(a,b)
            records.append(dict(task=task,split=split,seed=seed,mode=mode,completed=int(d['completed']),steps=len(d['actions']),success=bool(int(d['completed'])==GOALS),support_rate=float(d['support'].mean()),sha256=sha(p)))
    for task in TASKS:
        totals[task]={}
        for split in ('id','joint','joint_delay'):
            g={m:[r for r in records if (r['task'],r['split'],r['mode'])==(task,split,m)] for m in MODES};n=DESIGN[split][1];require(all(len(v)==n for v in g.values()),'Incomplete paired runs')
            totals[task][split]={m:dict(n=n,success=float(np.mean([r['success'] for r in rs])),mean_completed=float(np.mean([r['completed'] for r in rs])),mean_steps=float(np.mean([r['steps'] for r in rs]))) for m,rs in g.items()}
            totals[task][split]['paired']={m:[int(a['success'])-int(b['success']) for a,b in zip(g[m],g['greedy'])] for m in ('guarded','lookahead')}
    write(root/'audit.json',dict(status='sequential_simulator_trace_audit',records=records,totals=totals,limits='Custom sequential simulator task, state-only planning; no physical transfer, certified safety, official benchmark comparability, or novelty claim. Trace audit does not independently rerun physics.'))

def media(root,out):
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=read(root/'audit.json');require(report['status']=='sequential_simulator_trace_audit','Audit required');out.mkdir(parents=True,exist_ok=True);selected=[]
    for task in TASKS:
        for split in ('id','joint','joint_delay'):
            for mode in MODES:
                for success in (True,False):
                    rs=[r for r in report['records'] if (r['task'],r['split'],r['mode'],r['success'])==(task,split,mode,success)]
                    if not rs:selected.append(dict(task=task,split=split,mode=mode,success=success,status='no_observed_example'));continue
                    r=min(rs,key=lambda r:r['seed']);p=root/task/split/f"{r['seed']}-{mode}.npz";require(sha(p)==r['sha256'],'Changed media source');d=checked(p);stem=f"{task}-{split}-{mode}-{'success' if success else 'failure'}-{r['seed']}"
                    with imageio.get_writer(out/(stem+'.mp4'),fps=3.125,codec='libx264',macro_block_size=None) as w:
                        for im in d['rgb']:w.append_data(im)
                    ids=np.linspace(0,len(d['rgb'])-1,5,dtype=int);fig,axs=plt.subplots(2,3,figsize=(11,7),layout='constrained');
                    for ax,i in zip(axs.ravel()[:5],ids):ax.imshow(d['rgb'][i]);ax.set_title(f"step {d['frame_steps'][i]}");ax.axis('off')
                    ax=axs.ravel()[-1];ax.plot(*d['raw'][:,3:5].T);ax.scatter(*d['goals'].T,marker='x');
                    for i,g in enumerate(d['goals']):ax.annotate(str(i+1),g)
                    ax.set_aspect('equal');ax.set_title(f"{r['completed']}/3 goals");fig.suptitle(stem);fig.savefig(out/(stem+'.png'),dpi=180);plt.close(fig);selected.append(dict(**r,video=stem+'.mp4',figure=stem+'.png'))
    write(out/'media.json',selected)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('collect','fit','evaluate','audit','media'),required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--limit',type=int,default=16);a=p.parse_args();require(a.limit>0,'Positive limit required');contract(a.root)
    if a.stage=='collect':execute(a.root,True,a.limit)
    elif a.stage=='fit':fit_all(a.root)
    elif a.stage=='evaluate':execute(a.root,False,a.limit)
    elif a.stage=='audit':audit(a.root)
    else:require(a.out is not None,'--out required');media(a.root,a.out)
if __name__=='__main__':main()
