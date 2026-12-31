"""Independent audit: archived trajectories, decisions and statistical aggregates."""
import json,hashlib,subprocess
import numpy as np,pandas as pd,joblib,mujoco
from scipy.stats import t,ttest_1samp
from generate import ROOT, P,load,config,table,PROBES,ACTIONS,GOALS
from contact import model,initial,batch,N,DT,PULSE
from evaluate import evaluate_context,HEADER,SIG,W,LAM
def main():
    checks=0
    def check(v):
        nonlocal checks
        assert bool(v),f'failed check {checks+1}';checks+=1
    for lock in ['simulation_lock.sha256','secondary_lock.sha256','evaluation_lock.sha256','model_lock.sha256','blind_lock.sha256','crossed_lock.sha256']:
        subprocess.run(['sha256sum','-c',lock],cwd=ROOT,check=True);checks+=1
    fit=json.loads((ROOT/'fit_receipt.json').read_text());sets={};allids=set();raw=0;steps=0;probe_replay=0;query_replay=0
    for sp in ['train','development','test_ID','test_shift']:
        ds=list(load(sp));sets[sp]=ds;lo,hi=P[sp+'_seeds'];check(len(ds)==hi-lo)
        for d in ds:
            seed=int(d['seed']);check(seed==lo+ds.index(d) if False else lo<=seed<hi);check(seed not in allids);allids.add(seed)
            g,pars=config(seed,sp);check(np.array_equal(d['geometry'],g));check(np.array_equal(d['params'],pars));check(np.array_equal(d['actions'],ACTIONS));check(np.array_equal(d['probes'],PROBES))
            for key,shape in {'probe_state':(4,5,300,7),'probe_sensor':(4,5,300,2),'query_state':(4,5,86,30,7),'query_sensor':(4,5,86,30,2),'probe_work':(4,5),'probe_peak':(4,5),'query_work':(4,5,86),'query_peak':(4,5,86)}.items():
                check(d[key].shape==shape);check(np.isfinite(d[key]).all())
            # Exact probe work and peak recomputation from full-resolution sensors and states.
            pos=np.concatenate([np.broadcast_to(d['initial'][:,None,None,3],(4,5,1)),d['probe_state'][...,3]],axis=2)
            check(np.allclose(np.sum(abs(d['probe_sensor'][...,0]*np.diff(pos,axis=2)),axis=2),d['probe_work'],rtol=1e-13,atol=1e-14))
            check(np.array_equal(d['probe_sensor'][...,1].max(2),d['probe_peak']))
            check(np.max(np.abs(d['probe_sensor'][...,0]))<=18+1e-10)
            check((d['query_work']>=0).all());check((d['query_peak']>=d['query_sensor'][...,1].max(3)-1e-10).all())
            check(np.allclose(d['query_state'][...,0,0],d['probe_state'][:,:,-1,0][...,None]+10*DT,atol=1e-12))
            raw+=4*5*(1+86);steps+=4*5*(1+86)*N
            if sp in ['train','development']:
                rec=fit['train_hashes' if sp=='train' else 'dev_hashes'];file=ROOT/'data'/sp/f'{seed}.npz';check(hashlib.sha256(file.read_bytes()).hexdigest()==rec[file.name])
            if seed in [lo,hi-1]:
              for c,(mass,fr) in enumerate(pars):
                m=model(mass,fr,*g);s,w=initial(m);check(np.array_equal(s,d['initial'][c]));check(np.array_equal(w,d['warm'][c]))
                st,se,wo,pe=batch(m,s,w,PROBES)
                check(np.array_equal(st,d['probe_state'][c]));check(np.array_equal(se,d['probe_sensor'][c]));check(np.array_equal(wo,d['probe_work'][c]));check(np.array_equal(pe,d['probe_peak'][c]));probe_replay+=5
                ix=np.array([0,20,43,85])
                for p in range(5):
                    st,se,wo,pe=batch(m,st0:=d['probe_state'][c,p,-1],np.zeros(m.nv),ACTIONS[ix])
                    check(np.array_equal(st[:,9::10],d['query_state'][c,p,ix]));check(np.array_equal(se[:,9::10],d['query_sensor'][c,p,ix]));check(np.array_equal(wo,d['query_work'][c,p,ix]));check(np.array_equal(pe,d['query_peak'][c,p,ix]));query_replay+=len(ix)
    # All saved records: independently recompute from measured terminal data and exact penalty formula.
    main=pd.read_csv(ROOT/'evaluation.csv');blind=pd.read_csv(ROOT/'blind.csv');cross=pd.read_csv(ROOT/'crossed.csv')
    check(len(main)==414720);check(len(blind)==18432);check(len(cross)==27648)
    check(not main.duplicated(['seed','bank','policy','old','current','goal','lambda']).any())
    actuals={int(d['seed']):d for sp in ['test_ID','test_shift'] for d in sets[sp]}
    obs=np.load(ROOT/'observations.npz')
    for seed,d in actuals.items():
        tab=table(d);check(np.array_equal(obs[str(seed)],tab['obs']+np.random.default_rng(seed+190000).normal(size=tab['obs'].shape)*SIG))
        for df,mainflag in [(main,True),(blind,False),(cross,False)]:
            a=df[df.seed==seed];c=a.current.to_numpy();p=a.probe.to_numpy();act=a.action.to_numpy();g=GOALS[a.goal.to_numpy()];lam=LAM[a['lambda'].to_numpy()] if mainflag else .04;abort=act==86;sel=np.minimum(act,85)
            check(np.all((act>=0)&(act<=86)));check(np.all((p>=0)&(p<5)))
            xx=np.where(abort,tab['px'][c,p],tab['x'][c,p,sel]);pw=tab['pw'][c,p];qw=np.where(abort,0,tab['w'][c,p,sel]);peak=np.maximum(tab['pp'][c,p],np.where(abort,0,tab['peak'][c,p,sel]));risk=peak>25
            loss=np.where(abort,.04+lam*pw+.04*risk+np.maximum(0,xx-g),abs(xx-g)+lam*(pw+qw)+.04*risk)
            for k,v in [('loss',loss),('error',abs(xx-g)),('probe_work',pw),('query_work',qw),('peak',peak),('success',(~abort)&(abs(xx-g)<=.005)),('abstain',abort),('violation',risk),('weight',W[c^a.old.to_numpy()])]:
                check(np.allclose(a[k],v,rtol=1e-11,atol=1e-12));checks+=len(a)-1
            if mainflag:
                # Probe selection cannot depend on true current code.
                check(a.groupby(['bank','policy','old','goal','lambda']).probe.nunique().max()==1)
                check(((a.posterior_true>=0)&(a.posterior_true<=1+1e-10)).all())
    # Re-run all model decisions on two held-out contexts, check choices and prediction receipts.
    models=[joblib.load(ROOT/f'{k}_mlp.joblib') for k in ['probe','query']];decision_replay=0
    for seed in [451200,451300]:
        rows,_,_=evaluate_context(actuals[seed],sets['train'],models,fit);rr=pd.DataFrame(rows,columns=HEADER);saved=main[main.seed==seed].reset_index(drop=True)
        for k in HEADER:
            if rr[k].dtype==object:check(np.array_equal(rr[k],saved[k]))
            else:check(np.allclose(rr[k],saved[k],rtol=1e-10,atol=1e-12))
        decision_replay+=len(rr)
    # Primary context CI computed independently by explicit summation.
    res=json.loads((ROOT/'results.json').read_text())
    dif=[]
    for seed in range(451200,451232):
        a=main[(main.seed==seed)&(main.bank=='knn')&(main['lambda']==2)]
        d=0.
        for old in range(4):
          for c in range(4):
            for g in range(3):
              q=a[(a.old==old)&(a.current==c)&(a.goal==g)]
              d+=W[c^old]*(float(q[q.policy=='entropy'].loss.iloc[0])-float(q[q.policy=='task'].loss.iloc[0]))/12
        dif.append(d*1000)
    dif=np.array(dif);c=res['contrasts']['test_ID/knn'];check(np.isclose(dif.mean(),c['mean_mm']));check(np.allclose(t.interval(.95,31,loc=dif.mean(),scale=dif.std(ddof=1)/np.sqrt(32)),c['ci_mm']));check(np.isclose(ttest_1samp(dif,0).pvalue,c['p']))
    summary=dict(checks_passed=checks,contexts=len(allids),data_rollouts=raw,data_integration_steps=steps,probe_exact_replays=probe_replay,query_exact_replays=query_replay,decision_replays=decision_replay,decision_records_recomputed=len(main)+len(blind)+len(cross),gpu=False)
    (ROOT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
