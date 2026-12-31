from run import *
import physics, fast
# Validated bitwise identical C implementation. No change to dynamics, observation, action or risk.
physics.macro=fast.macro
macro=fast.macro
import run as base
base.macro=fast.macro
def collect_episode(arg):
    seed,dom=arg;rng=np.random.default_rng(seed);order=rng.permutation(3);pars=[params(seed+10+i,dom,int(i)) for i in order];schedule=[0,0,1,1,0,0,2,2]
    m=make(pars[0]);d=init(m,rng.uniform(-.025,.025));initial=float(d.qpos[0]);h=[]
    for _ in range(2):
        old=obs(d);r,c,w,tr=macro(m,d,0,True);h.append(np.r_[old,0,obs(d),r,c,w])
    signs=np.array([1,-1,1,-1,1,-1,1,-1])*rng.choice([-1,1]);goals=signs*rng.uniform(.085,.11,8)
    model=joblib.load(ROOT/'model.joblib');model.n_jobs=1
    samples=[];records=[];traces=[]
    for j,g in enumerate(goals):
        if j in [2,4,6]:m=make(pars[schedule[j]]);d=transfer(m,d)
        for k in range(8):
            s=obs(d);last=h[-1].copy()
            if k==3:
                y,b=branches(m,d)
                samples.append((seed*10+j,pars[schedule[j]],s,last,y,b,margin(s[0],s[3],s[1],s[2])<=0))
            p=prediction(model,s,last[None]);a=5 if k>=6 else choose(p,g,'direct')[0]
            r,c,w,tr=macro(m,d,a,True);n=obs(d);h.append(np.r_[s,a,n,r,c,w]);records.append(np.r_[j,k,a,s,n,r,c,w,g]);traces.append(tr)
    path=ROOT/'collection'/dom;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'{seed}.npz',records=records,traces=traces,params=pars,schedule=schedule,goals=goals)
    return samples
def collect(name,seed,n,dom):
    with ProcessPoolExecutor(max_workers=8) as ex: ss=list(ex.map(collect_episode,[(seed+i,dom) for i in range(n)],chunksize=1))
    rows=[r for seq in ss for r in seq];d={k:np.array(v) for k,v in zip(KEYS,zip(*rows))}
    np.savez_compressed(ROOT/(name+'.npz'),**d);print('collected',name,len(rows),'from',n,'actual episodes',flush=True);return d
def fit2(name,*data):
    d={k:np.concatenate([v[k] for v in data]) for k in KEYS}
    x=np.concatenate([feature(s,h[None]) for s,h in zip(d['state'],d['history'])]);y=d['y'].reshape(-1,7);b=d['tails'].reshape(-1,4,3)
    tg=np.c_[y[:,:4],np.maximum(b[...,0],b[...,1])]
    model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,max_features=.85,random_state=53,n_jobs=4);model.fit(x,tg);model.n_jobs=1
    joblib.dump(model,ROOT/(name+'.joblib'),compress=3);return model
def evaluate(name,model,d):
    pp=np.array([prediction(model,s,h[None]) for s,h in zip(d['state'],d['history'])]);np.save(ROOT/(name+'_pred.npy'),pp);return metrics(d,pp)
def closed_ext(arg):
    seed,dom,arm=arg
    # The primary closed implementation is reused without changing its physical protocol.
    # Set a local model lookup only within this process; distinct output namespace.
    oldload=joblib.load
    def load(p,*args,**kw):
        return oldload(ROOT/(arm+'.joblib'),*args,**kw)
    # execute a separate copy of the function with output path and model path injected
    return run_ext(seed,dom,arm)
def run_ext(seed,dom,arm):
    rng=np.random.default_rng(seed);order=rng.permutation(3);pars=[params(seed+10+i,dom,int(i)) for i in order];schedule=[0,0,1,1,0,0,2,2]
    m=make(pars[0]);d=init(m,rng.uniform(-.025,.025));h=[]
    for _ in range(2):
        old=obs(d);r,c,w,_=macro(m,d,0);h.append(np.r_[old,0,obs(d),r,c,w])
    signs=np.array([1,-1,1,-1,1,-1,1,-1])*rng.choice([-1,1]);goals=signs*rng.uniform(.085,.11,8)
    model=joblib.load(ROOT/('model.joblib' if arm=='original' else arm+'.joblib'));model.n_jobs=1
    rec=[];traces=[];stages=[];predictions=[]
    for j,g in enumerate(goals):
        if j in [2,4,6]:m=make(pars[schedule[j]]);d=transfer(m,d)
        for k in range(8):
            s=obs(d);hist=np.array(h[-1:]);p=prediction(model,s,hist)
            a,eligible=choose(p,g,'direct') if k<6 else (5,True)
            r,c,w,tr=macro(m,d,a,True);n=obs(d);h.append(np.r_[s,a,n,r,c,w]);traces.append(tr)
            rec.append(np.r_[j,k,a,eligible,s,n,r,c,w,p[a],g]);predictions.append(p)
        rr=np.array(rec[-8:]);e=abs(d.qpos[0]-g);v=abs(d.qvel[0]);risk=(rr[:,20]>0).any()
        stages.append([e,v,risk,e<=.045 and v<=.08 and not risk])
    path=ROOT/'allocation_closed'/dom/arm;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'{seed}.npz',records=rec,traces=traces,stages=stages,params=pars,schedule=schedule,goals=goals,initial=rec[0][4],predictions=predictions)
    return seed,dom,arm
def main():
    source=dict(np.load(ROOT/'train.npz'))
    on=collect('onpolicy',1600000,30,'ID');rnd=generate('random_extra',[(1700000+i,'ID') for i in range(240)],context,KEYS)
    fit2('onpolicy_model',source,on);fit2('random_model',source,rnd)
    jobs=[(1800000+i,c,a) for c in COHORTS for i in range(12) for a in ['original','onpolicy_model','random_model']]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(closed_ext,jobs,chunksize=1)):
            if i%24==0:print('allocation closed',i+1,r,flush=True)
    print('allocation complete',len(jobs),flush=True)
    adapt=collect('tether_adapt',1900000,15,'tether')
    rng=np.random.default_rng(5678);sel=rng.choice(len(source['seed']),len(adapt['seed']),False);old={k:v[sel] for k,v in source.items()}
    upd=fit2('new_only',adapt,adapt) # same fitted row count; duplication is not more unique data
    replay=fit2('rehearsal',old,adapt);frozen=joblib.load(ROOT/'model.joblib');frozen.n_jobs=1
    out={}
    for c in ['ID','tether','weak_pad']:
        d=generate('retention_'+c,[(2000000+i,c) for i in range(80)],context,KEYS)
        out[c]={n:evaluate('retention_'+c+'_'+n,m,d) for n,m in [('frozen',frozen),('new_only',upd),('rehearsal',replay)]}
    (ROOT/'retention_results.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
