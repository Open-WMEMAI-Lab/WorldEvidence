"""Independently replay traces and recompute decision metrics."""
from bank import *
from scipy.stats import t
def ci(x):
    a=np.asarray(x);m=float(a.mean());h=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)));return [m,m-h,m+h]
def replay_file(arg):
    root,dom,arm,path=arg;dct=dict(np.load(path));seed=int(path.stem);rng=np.random.default_rng(seed);rng.permutation(3)
    m=make(dct['params'][0]);d=init(m,rng.uniform(-.025,.025));h=[]
    for _ in range(2):
        s=obs(d);r,c,w,_=macro(m,d,0);h.append(np.r_[s,0,obs(d),r,c,w])
    prob=np.ones(3)/3
    is_collection=root=='collection';is_bank=root=='bank_closed';pred_count=0;branch_count=0
    if is_collection:
        data=dict(np.load(ROOT/('onpolicy.npz' if dom=='ID' else 'tether_adapt.npz')))
        model=joblib.load(ROOT/'model.joblib');model.n_jobs=1
    elif is_bank:models=[make(p) for p in SOURCE]
    else:
        model=None if arm.startswith('exact') else joblib.load(ROOT/('model.joblib' if root=='closed' or arm=='original' else arm+'.joblib'))
        if model:model.n_jobs=1
    for i,row in enumerate(dct['records']):
        j,k,a=map(int,row[:3])
        if k==0 and j in [2,4,6]:
            m=make(dct['params'][dct['schedule'][j]]);d=transfer(m,d)
        s=obs(d);st=3 if is_collection else 4
        np.testing.assert_array_equal(s,row[st:st+8])
        if is_collection:
            p=prediction(model,s,np.array(h[-1:]))
            assert a==(5 if k>=6 else choose(p,dct['goals'][j],'direct')[0]);pred_count+=1
            if k==3:
                ix=np.where(data['seed']==seed*10+j)[0];assert len(ix)==1;ix=ix[0]
                np.testing.assert_array_equal(s,data['state'][ix]);np.testing.assert_array_equal(h[-1],data['history'][ix])
                y,b=branches(m,d);np.testing.assert_array_equal(y,data['y'][ix]);np.testing.assert_array_equal(b,data['tails'][ix]);branch_count+=1
        elif is_bank:
            pp=dct['predictions'][i];np.testing.assert_array_equal(prob,dct['probabilities'][i])
            weights=np.ones(1) if arm=='exact' else np.array([0.,1.,0.]) if arm=='nominal' else .9*prob+.1/3
            yy=np.einsum('k,kaf->af',weights,pp);risk=np.max(pp[:,:,8],axis=0) if arm=='robust' else yy[:,8];valid=risk<=0
            score=abs(yy[:,0]-dct['goals'][j])+.035*abs(yy[:,3]);expected=5 if k>=6 or (j in [2,5] and k<2) or not valid.any() else int(np.argmin(np.where(valid,score,np.inf)))
            assert a==expected and bool(row[3])==bool(valid.any())
            if i in [0,31]:
                fresh=table(m,d)[None] if arm=='exact' else np.array([table(mm,reconstruct(mm,s)) for mm in models])
                np.testing.assert_array_equal(fresh,pp);pred_count+=1
        else:
            p=dct['predictions'][i]
            if k>=6:assert a==5
            else:
                aa,ok=choose(p,dct['goals'][j],arm if root=='closed' else 'direct');assert a==aa and ok==bool(row[3])
                if model is not None and i%8==0:
                    np.testing.assert_allclose(prediction(model,s,np.array(h[-1:])),p,atol=1e-13,rtol=0);pred_count+=1
                elif model is None and i==0:
                    if arm=='exact_immediate':
                        for aa in ACTIONS:
                            z=clone(d);rr,_,_,_=macro(m,z,aa);np.testing.assert_array_equal(p[aa,:3],[z.qpos[0],z.qvel[0],rr])
                    else:
                        y,b=branches(m,d);np.testing.assert_array_equal(p,np.c_[y[:,:4],np.maximum(b[...,0],b[...,1])])
                    pred_count+=1
        r,c,w,tr=macro(m,d,a,True);n=obs(d);np.testing.assert_array_equal(tr,dct['traces'][i]);np.testing.assert_array_equal(n,row[st+8:st+16]);np.testing.assert_array_equal([r,c,w],row[st+16:st+19]);h.append(np.r_[s,a,n,r,c,w])
        if is_bank and arm!='exact':
            e=(pp[:,a,:6]-n[None,:6])/np.array([.02,.02,.02,.12,.12,.12]);ll=np.maximum(-.5*np.sum(e**2,axis=1),-50)
            log=np.log(.9*prob+.1/3)+ll;prob=np.exp(log-log.max());prob/=prob.sum()
    if not is_collection:
        rec=dct['records'].reshape(8,8,-1);e=abs(rec[:,-1,12]-dct['goals']);v=abs(rec[:,-1,15]);risk=(rec[:,:,20]>0).any(1)
        if is_bank:
            hold=np.array([j in [2,5] for j in range(8)])
            drift=np.array([max(abs(dct['traces'][j*8+2:j*8+8,:,1].ravel()-dct['goals'][j])) for j in range(8)])
            good=(~risk)&(v<=.08)&np.where(hold,drift<=.035,e<=.045)
            np.testing.assert_allclose(dct['stages'],np.c_[e,v,risk,good,hold,drift],rtol=0,atol=1e-14)
        else:
            good=(~risk)&(v<=.08)&(e<=.045);np.testing.assert_allclose(dct['stages'],np.c_[e,v,risk,good],rtol=0,atol=1e-14)
    return len(dct['records']),pred_count,branch_count
def check_context(arg):
    name,i,dom=arg;d=dict(np.load(ROOT/(name+'.npz')));r=context((int(d['seed'][i]),dom))
    for k,v in zip(KEYS,r):np.testing.assert_array_equal(v,d[k][i])
    return 1
def check_pair(i):
    d=dict(np.load(ROOT/'paired.npz'));r=pair(int(d['seed'][i]))
    for k,v in zip(['seed','state','history','params_a','params_b','y_a','y_b','tails_a','tails_b','valid'],r):np.testing.assert_array_equal(v,d[k][i])
    return 1
def cohort_summary(root):
    out={}
    for dom in COHORTS:
        out[dom]={};rows={}
        for arm in sorted((ROOT/root/dom).iterdir()):
            paths=sorted(arm.glob('*.npz'));assert len(paths)==12
            vals=[]
            for f in paths:
                d=dict(np.load(f));s=d['stages'];rec=d['records'];rest=s[:,4].astype(bool) if root=='bank_closed' else np.zeros(8,bool)
                vals.append([s[:,3].mean(),s[:,2].any(),s[:,3].all(),s[:,3][~rest].mean(),s[:,3][rest].mean() if rest.any() else -1,rec[:,21].sum(),rec[:,22].sum(),s[:,0].mean(),rec[:,20].max()])
            rows[arm.name]=np.array(vals)
            out[dom][arm.name]=dict(zip(['safe_stage','episode_risk','full_success','move_success','hold_success','contact_microstep_pairs','mechanical_work_J','mean_error_m','max_margin'],np.array(vals).mean(0).tolist()))
        comparisons={'closed':('direct','immediate'),'allocation_closed':('onpolicy_model','random_model'),'bank_closed':('adaptive','nominal')} 
        a,b=comparisons[root];out[dom]['paired_difference_'+a+'_'+b]={'stage':ci(rows[a][:,0]-rows[b][:,0]),'risk':ci(rows[a][:,1]-rows[b][:,1])}
    return out
if __name__=='__main__':
    dataset_names=['train','cal']+COHORTS+['random_extra','retention_ID','retention_tether','retention_weak_pad']
    jobs=[]
    for n in dataset_names:
        d=dict(np.load(ROOT/(n+'.npz')));dom=n.removeprefix('retention_') if n.startswith('retention_') else n if n in COHORTS else 'ID'
        jobs.extend((n,i,dom) for i in [0,len(d['seed'])//2,len(d['seed'])-1])
    with ProcessPoolExecutor(max_workers=8) as ex:
        n=sum(ex.map(check_context,jobs,chunksize=1));npair=sum(ex.map(check_pair,range(100),chunksize=1))
    # Recompute all stored fixed-context diagnostic counts and learned predictions.
    model=joblib.load(ROOT/'model.joblib');model.n_jobs=1;old=json.loads((ROOT/'offline_results.json').read_text())
    for c in ['cal']+COHORTS:
        d=dict(np.load(ROOT/(c+'.npz')));p=np.load(ROOT/(c+'_pred.npy'))
        for i in [0,len(p)//2,len(p)-1]:np.testing.assert_allclose(prediction(model,d['state'][i],d['history'][i][None]),p[i],atol=1e-13,rtol=0)
        assert metrics(d,p)==old[c]
    assert paired_metrics(dict(np.load(ROOT/'paired.npz')))==old['paired']
    retain=json.loads((ROOT/'retention_results.json').read_text())
    for c in retain:
        d=dict(np.load(ROOT/('retention_'+c+'.npz')))
        for a in retain[c]:
            p=np.load(ROOT/('retention_'+c+'_'+a+'_pred.npy'));assert metrics(d,p)==retain[c][a]
    tasks=[]
    for root in ['closed','allocation_closed','bank_closed','collection']:
        if root=='collection':
            tasks.extend((root,f.parent.name,'collection',f) for f in sorted((ROOT/root).rglob('*.npz')))
        else:
            tasks.extend((root,f.parent.parent.name,f.parent.name,f) for f in sorted((ROOT/root).rglob('*.npz')))
    assert len(tasks)==240+144+192+45
    totals=np.zeros(3,int)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(replay_file,tasks,chunksize=1)):
            totals+=r
            if i%80==0:print('replayed',i+1,'totals',totals.tolist(),flush=True)
    result={'checked_contexts':n,'checked_paired_contexts':npair,'replayed_episodes':len(tasks),'replayed_macros':int(totals[0]),'recomputed_prediction_checks':int(totals[1]),'onpolicy_branch_state_checks':int(totals[2]),'primary':cohort_summary('closed'),'allocation':cohort_summary('allocation_closed'),'bank':cohort_summary('bank_closed')}
    (ROOT/'verification_results.json').write_text(json.dumps(result,indent=2));print('verified',len(tasks),totals.tolist(),flush=True)
