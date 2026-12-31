from verify_analyze import *
def main():
    qs=json.loads((ROOT/'calibration.json').read_text());qs['policy_risk']=json.loads((ROOT/'extension_results.json').read_text())['selected'];qs['policy_minfallback']=qs['policy_risk'];models=joblib.load(ROOT/'models.joblib')
    for m in models:m.n_jobs=1
    closed_results={};nclosed=0;nmacro=0
    for cohort in PROT['cohorts']:
        closed_results[cohort]={};allrows={}
        for arm in ['marginal','policy_risk','policy_minfallback','exact']:
            rows=[]
            paths=sorted((ROOT/'sequential_extension'/cohort/arm).glob('*.npz'));assert len(paths)==20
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
                        if arm=='policy_minfallback' and not ok:a=int(np.argmin(p[:,4]))
                        assert a==int(r[2]) and ok==bool(r[3])
                g=D['goals'];fs=rec.reshape(8,3,-1)
                err=np.linalg.norm(fs[:,-1,4:6]-g,axis=1);risk=(fs[:,:,8]>0).any(1);good=(err<=.055)&~risk
                np.testing.assert_allclose(D['stages'][:,1],err,atol=1e-15);np.testing.assert_array_equal(D['stages'][:,2],risk);np.testing.assert_array_equal(D['stages'][:,3],good)
                rows.append([good.mean(),good.all(),risk.any(),np.mean(rec[:,3]),np.mean(rec[:,8]>0),np.mean((rec[:,8]>0)&(rec[:,3]>0)),err.mean(),np.mean((rec[:,8]>0)&(rec[:,3]==0))])
                nclosed+=1;nmacro+=len(rec)*4
            allrows[arm]=np.array(rows)
            closed_results[cohort][arm]=dict(zip(['safe_stage','safe_episode','episode_risk','accept','chunk_risk','unsafe_accepted_joint','mean_goal_error_m','unsafe_fallback_joint'],np.mean(rows,axis=0).tolist()))
        closed_results[cohort]['policy_minfallback_minus_policy_risk']={'safe_stage':ci(allrows['policy_minfallback'][:,0]-allrows['policy_risk'][:,0]),'episode_risk':ci(allrows['policy_minfallback'][:,2]-allrows['policy_risk'][:,2])}
    result=dict(closed_episodes=nclosed,closed_macros_replayed=nmacro,closed_results=closed_results)
    (ROOT/'sequential_extension_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
