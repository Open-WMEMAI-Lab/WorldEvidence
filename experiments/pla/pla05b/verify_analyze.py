import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import numpy as np
from scipy.stats import t
from run import *
def ci(v):
    v=np.asarray(v,float);m=v.mean();h=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return [float(m),float(m-h),float(m+h)]
def check_trace(tr,y):
    p=tr[...,1:3];v=tr[...,4:6]
    out=np.maximum.reduce([np.linalg.norm(v,axis=-1)/.75-1,abs(p[...,0])/.5-1,abs(p[...,1])/.29-1,np.minimum(1-abs(p[...,0])/.042,1-abs(p[...,1])/.065)]).max(-1)
    np.testing.assert_allclose(out,y[...,4],rtol=0,atol=1e-14)
    np.testing.assert_array_equal(y[...,:4],np.concatenate([p[...,-1,:],v[...,-1,:]],axis=-1))
def main():
    qs=json.loads((ROOT/'calibration.json').read_text());models=joblib.load(ROOT/'models.joblib')
    for m in models:m.n_jobs=1
    nbranch=0;nreplay=0;selected_contrast={}; closed_results={};nclosed=0;nmacro=0
    for name in ['train','cal']+PROT['cohorts']:
        D=dict(np.load(ROOT/f'{name}.npz'))
        check_trace(D['trace'],D['y']); nbranch+=len(D['seed'])*33
        cohort=name if name in PROT['cohorts'] else 'ID'
        for i in [0,len(D['seed'])//2,len(D['seed'])-1]:
            row=bundle((int(D['seed'][i]),cohort))
            np.testing.assert_array_equal(row[-1],D['trace'][i]);nreplay+=33
        if name=='train':continue
        P=dict(np.load(ROOT/f'{name}_pred.npz'))
        for i in [0,len(D['seed'])//2,len(D['seed'])-1]:np.testing.assert_allclose(predict(models,D['state'][i],D['history'][i]),P['pred'][i],atol=1e-12,rtol=0)
        resid=D['y'][:,:,4]-P['pred'][:,:,4]
        if name=='cal':
            assert qs['marginal']==max(0,qconformal(resid[np.arange(len(resid)),P['random_idx']]))
            assert qs['menu_max']==max(0,qconformal(resid.max(1)))
            continue
        vals={}
        for method,q in qs.items():
            picks=[choose(p,g,q) for p,g in zip(P['pred'],D['goal'])]
            a=np.array([x[0] for x in picks]);accept=np.array([x[1] for x in picks]);idx=np.arange(len(a))
            vals[method]=dict(miss=(resid[idx,a]>q),accept=accept,unsafe=D['y'][idx,a,4]>0)
        selected_contrast[name]={'marginal_minus_menu_selected_miss':ci(vals['marginal']['miss'].astype(float)-vals['menu_max']['miss']),'menu_minus_marginal_acceptance':ci(vals['menu_max']['accept'].astype(float)-vals['marginal']['accept']),'menu_minus_marginal_actual_risk':ci(vals['menu_max']['unsafe'].astype(float)-vals['marginal']['unsafe'])}
    for cohort in PROT['cohorts']:
        closed_results[cohort]={};allrows={}
        for arm in ['point','marginal','menu_max','exact']:
            rows=[]
            paths=sorted((ROOT/'closed'/cohort/arm).glob('*.npz'));assert len(paths)==20
            for path in paths:
                D=dict(np.load(path));rec=D['records'];check_trace(D['traces'],rec[:,4:9])
                assert len(rec)==24 and len(D['stages'])==8
                # Replay all executed actions from actual initial state and switch schedule.
                dom='box' if cohort=='ID' else 'cylinder' if cohort=='mass_friction_shift' else 'tether'
                m=make_model(D['params'][0],dom);d=start(m,D['initial'])
                for _ in range(2):step(m,d,ACTIONS[0])
                for i,r in enumerate(rec):
                    j=int(r[0])
                    if i%6==0 and i:
                        m=make_model(D['params'][j//2],dom);d=switch(m,d)
                    y,tr=rollout(m,d,MENU[int(r[2])])
                    np.testing.assert_array_equal(tr,D['traces'][i]);np.testing.assert_array_equal(y,r[4:9])
                    if arm=='exact':
                        a,ok=choose(D['exact_all'][i],D['goals'][j],0);assert a==int(r[2]) and ok==bool(r[3])
                    elif i%6==0:
                        p=predict(models,r[14:18],r[18:38].reshape(2,10));a,ok=choose(p,D['goals'][j],qs[arm])
                        assert a==int(r[2]) and ok==bool(r[3])
                g=D['goals'];fs=rec.reshape(8,3,-1)
                err=np.linalg.norm(fs[:,-1,4:6]-g,axis=1);risk=(fs[:,:,8]>0).any(1);good=(err<=.055)&~risk
                np.testing.assert_allclose(D['stages'][:,1],err,atol=1e-15);np.testing.assert_array_equal(D['stages'][:,2],risk);np.testing.assert_array_equal(D['stages'][:,3],good)
                rows.append([good.mean(),good.all(),risk.any(),np.mean(rec[:,3]),np.mean(rec[:,8]>0),np.mean((rec[:,8]>0)&(rec[:,3]>0)),err.mean(),np.mean((rec[:,8]>0)&(rec[:,3]==0))])
                nclosed+=1;nmacro+=len(rec)*4
            allrows[arm]=np.array(rows)
            closed_results[cohort][arm]=dict(zip(['safe_stage','safe_episode','episode_risk','accept','chunk_risk','unsafe_accepted_joint','mean_goal_error_m','unsafe_fallback_joint'],np.mean(rows,axis=0).tolist()))
        closed_results[cohort]['menu_minus_marginal']={'safe_stage':ci(allrows['menu_max'][:,0]-allrows['marginal'][:,0]),'episode_risk':ci(allrows['menu_max'][:,2]-allrows['marginal'][:,2])}
    result=dict(offline_branches=nbranch,exact_branch_replays=nreplay,closed_episodes=nclosed,closed_macros_replayed=nmacro,offline_paired=selected_contrast,closed_results=closed_results)
    (ROOT/'verification_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
