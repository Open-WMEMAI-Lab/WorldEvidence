from run import *
def closed(arg):
    seed,cohort,arm,qs=arg
    models=None if arm=='exact' else joblib.load(ROOT/'models.joblib')
    # Avoid per-prediction worker creation.
    if models:
        for m in models:m.n_jobs=1
    r=np.random.default_rng(seed); modes=r.permutation(4); pp=[physical(r,cohort,int(k)) for k in modes]
    initial=np.array([r.choice([-1,1])*.22,r.choice([-1,1])*.15]);m=make_model(*pp[0]);d=start(m,initial)
    # All arms same initial two zero histories, physically executed.
    h=[]
    for _ in range(2):
        old=state(d);step(m,d,ACTIONS[0]);h.append(np.r_[old,ACTIONS[0],state(d)])
    dx=np.array([-np.sign(initial[0])*.12,0]);dy=np.array([0,-np.sign(initial[1])*.10]);goals=np.array([initial+dx,initial+dx+dy,initial+dy,initial,initial+dy,initial+dx+dy,initial+dx,initial])
    stages=[]; records=[]; traces=[]; exact_all=[]
    for j,g in enumerate(goals):
        if j and j%2==0:
            m=make_model(*pp[j//2]);d=switch(m,d)
        stage_risk=False
        for k in range(3):
            s=state(d); hist=np.array(h[-2:])
            if arm=='exact':
                pred,branch_traces=branches(m,d);exact_all.append(pred)
            else:pred=predict(models,s,hist)
            a,eligible=choose(pred,g,0 if arm=='exact' else qs[arm])
            if arm=='policy_minfallback' and not eligible:a=int(np.argmin(pred[:,4]))
            # Execute entire four-macro plan, preserving actual state and physics.
            trans=[];t=[]
            for ai in MENU[a]:
                old=state(d);tt=step(m,d,ACTIONS[ai]);h.append(np.r_[old,ACTIONS[ai],state(d)]);t.append(tt)
            trace=np.concatenate(t);actual=np.r_[state(d),margin(trace)]
            if arm=='exact':assert np.array_equal(actual,pred[a])
            stage_risk |= actual[4]>0
            records.append(np.r_[j,k,a,eligible,actual,pred[a],s,hist.ravel(),g])
            traces.append(trace)
        err=np.linalg.norm(state(d)[:2]-g);stages.append([j,err,stage_risk,(err<=.055 and not stage_risk)])
    path=ROOT/'sequential_extension'/cohort/arm;path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/f'{seed}.npz',stages=stages,records=records,traces=traces,params=np.array([a for a,b in pp]),initial=initial,goals=goals,exact_all=exact_all)
    return seed,cohort,arm

if __name__=='__main__':
    qs=json.loads((ROOT/'calibration.json').read_text())
    qs['policy_risk']=json.loads((ROOT/'extension_results.json').read_text())['selected']
    qs['policy_minfallback']=qs['policy_risk']
    assert qs['policy_risk']==.35
    jobs=[(900000+i,c,a,qs) for c in PROT['cohorts'] for i in range(20) for a in ['marginal','policy_risk','policy_minfallback','exact']]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(closed,jobs,chunksize=1)):
            if i%20==0:print('closed',i+1,r,flush=True)
    print('completed',len(jobs),flush=True)
