from allocation import *
def reconstruct(m,s):
    d=mujoco.MjData(m);d.qpos[:]=[s[0],s[6],s[1],s[2]];d.qvel[:]=[s[3],s[7],s[4],s[5]];mujoco.mj_forward(m,d);return d
def table(m,d):
    # First transition and fixed 2-macro active braking. Exact risk in candidate model.
    p=np.empty((7,10))
    for a in ACTIONS:
        n=clone(d);r,c,w,_=macro(m,n,a);s=obs(n);rr=r
        for j in range(2):
            rt,_,_,_=macro(m,n,5);rr=max(rr,rt)
        term=max(abs(n.qvel[0])/.08-1,abs(n.qvel[2])/.18-1,abs(n.qvel[3])/.18-1)
        p[a]=np.r_[s,max(rr,term),r]
    return p
def run_bank(arg):
    seed,dom,arm=arg;rng=np.random.default_rng(seed);order=rng.permutation(3);pars=[params(seed+10+i,dom,int(i)) for i in order];schedule=[0,0,1,1,0,0,2,2]
    m=make(pars[0]);d=init(m,rng.uniform(-.025,.025));source_models=[make(p) for p in SOURCE];prob=np.ones(3)/3
    for _ in range(2):macro(m,d,0)
    signs=np.array([1,-1,1,-1,1,-1,1,-1])*rng.choice([-1,1]);goals=signs*rng.uniform(.085,.11,8)
    rec=[];traces=[];stages=[];preds=[];probs=[]
    for j in range(8):
        if j in [2,4,6]:m=make(pars[schedule[j]]);d=transfer(m,d)
        hold=j in [2,5];g=float(d.qpos[0]) if hold else goals[j];goals[j]=g
        for k in range(8):
            s=obs(d)
            if arm=='exact':
                pp=table(m,d)[None];weights=np.ones(1)
            else:
                pp=np.array([table(mm,reconstruct(mm,s)) for mm in source_models])
                weights=np.array([0.,1.,0.]) if arm=='nominal' else .9*prob+.1/3
            yy=np.einsum('k,kaf->af',weights,pp)
            risk=np.max(pp[:,:,8],axis=0) if arm=='robust' else yy[:,8]
            score=abs(yy[:,0]-g)+.035*abs(yy[:,3]);eligible=risk<=0
            a=5 if k>=6 or (hold and k<2) or not eligible.any() else int(np.argmin(np.where(eligible,score,np.inf)))
            r,c,w,tr=macro(m,d,a,True);n=obs(d)
            rec.append(np.r_[j,k,a,bool(eligible.any()),s,n,r,c,w,g]);traces.append(tr);preds.append(pp);probs.append(prob.copy())
            if arm!='exact':
                e=(pp[:,a,:6]-n[None,:6])/np.array([.02,.02,.02,.12,.12,.12])
                ll=-.5*np.sum(e**2,axis=1);ll=np.maximum(ll,-50)
                log=np.log(.9*prob+.1/3)+ll;prob=np.exp(log-log.max());prob/=prob.sum()
        rr=np.array(rec[-8:]);risk=(rr[:,20]>0).any();e=abs(d.qpos[0]-g);v=abs(d.qvel[0]);drift=max(abs(np.concatenate(traces[-6:])[:,1]-g))
        success=not risk and v<=.08 and (drift<=.035 if hold else e<=.045)
        stages.append([e,v,risk,success,hold,drift])
    path=ROOT/'bank_closed'/dom/arm;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'{seed}.npz',records=rec,traces=traces,stages=stages,params=pars,schedule=schedule,goals=goals,predictions=preds,probabilities=probs)
    return seed,dom,arm
if __name__=='__main__':
    jobs=[(2100000+i,c,a) for c in COHORTS for i in range(12) for a in ['nominal','adaptive','robust','exact']]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(run_bank,jobs,chunksize=1)):
            if i%16==0:print('bank',i+1,r,flush=True)
    print('complete',len(jobs),flush=True)
