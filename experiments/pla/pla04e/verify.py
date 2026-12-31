"""Independent audit of physical records, allocation, choices, bound, statistics; CPU only."""
import hashlib,json,subprocess
import numpy as np,pandas as pd,joblib
from scipy.stats import t,ttest_1samp
from generate import ROOT,P,config,load,measured,target,inputs
from physics import model,initial,batch,N
from fit import select
from evaluate import predictions,goals
def main():
    checks=0;replays=0;raw=0;steps=0
    def check(v,n=1):
        nonlocal checks
        assert bool(v),f'check {checks} failed';checks+=n
    for lock in ['simulation_lock.sha256','fitting_lock.sha256','model_lock.sha256','evaluation_lock.sha256']:
        subprocess.run(['sha256sum','-c',lock],cwd=ROOT,check=True);checks+=1
    rec=json.loads((ROOT/'fit_receipts.json').read_text());sets={};allids=set()
    for split in P['seed_ranges']:
        ds=list(load(split));sets[split]=ds;lo,hi=P['seed_ranges'][split];check(len(ds)==hi-lo)
        for d in ds:
            seed=int(d['seed']);check(lo<=seed<hi and seed not in allids);allids.add(seed)
            pars,off,act=config(seed,split)
            check(np.array_equal(pars,d['params']));check(np.array_equal(off,d['offsets']));check(np.array_equal(act,d['actions']))
            for k,shape in {'cal_state':(2,N,11),'cal_sensor':(2,N,2),'prior':(2,5),'query_state':(2,len(off),len(act),N//30,11),'query_sensor':(2,len(off),len(act),N//30,2),'query_work':(2,len(off),len(act)),'query_peak':(2,len(off),len(act))}.items():
                check(d[k].shape==shape);check(np.isfinite(d[k]).all())
            check(np.array_equal(d['prior'][0],d['prior'][1]))
            for w in range(2):
                check(np.array_equal(d['prior'][w],measured(seed,d['cal_state'][w],d['cal_work'][w],d['cal_peak'][w])))
                # Independent full-resolution calibration work recompute (pusher initial qpos=0).
                v=d['cal_state'][w,:,5];check(np.isclose(abs(d['cal_sensor'][w,:,0]*np.diff(np.r_[0.,v])).sum(),d['cal_work'][w],rtol=1e-12,atol=1e-13))
                check(d['cal_sensor'][w,:,1].max()==d['cal_peak'][w]);check(np.max(abs(d['cal_sensor'][w,:,0]))<=18+1e-10)
            check((d['query_work']>=0).all());check((d['query_peak']>=d['query_sensor'][...,1].max(-1)-1e-11).all())
            raw+=2+2*len(off)*len(act);steps+=N*(2+2*len(off)*len(act))
            if split in ['train','dev']:check(hashlib.sha256((ROOT/'data'/split/f'{seed}.npz').read_bytes()).hexdigest()==rec[f'{split}_sha256'][str(seed)])
            if seed in [lo,hi-1]:
                for w in range(2):
                    width=pars[2+w];m=model(*pars[:2],width,0);s,wa=initial(m);cs,ce,cw,cp=batch(m,s,wa,[.06])
                    check(np.array_equal(cs[0],d['cal_state'][w]));check(np.array_equal(ce[0],d['cal_sensor'][w]));check(cw[0]==d['cal_work'][w]);check(cp[0]==d['cal_peak'][w]);replays+=1
                    for j,o in enumerate(off):
                        m=model(*pars[:2],width,o);s,wa=initial(m);check(np.array_equal(s,d['initial'][w,j]));check(np.array_equal(wa,d['warm'][w,j]))
                        ix=[int(np.argmin(abs(act-a))) for a in [0,.06,.10,.14,.16]]
                        q,e,wo,pk=batch(m,s,wa,act[ix]);check(np.array_equal(q[:,29::30],d['query_state'][w,j,ix]));check(np.array_equal(e[:,29::30],d['query_sensor'][w,j,ix]));check(np.array_equal(wo,d['query_work'][w,j,ix]));check(np.array_equal(pk,d['query_peak'][w,j,ix]));replays+=len(ix)
    for design,r in rec['allocations'].items():
        a,b,sel,pair,work=select(sets['train'],design)
        check(hashlib.sha256(a.tobytes()).hexdigest()==r['X_sha256']);check(hashlib.sha256(b.tobytes()).hexdigest()==r['Y_sha256']);check(len(a)==10496);check(np.isclose(sum(work),r['actual_query_work_J']))
        # Independently check selections and balanced strata counts.
        cnt=np.zeros((2,2),int);observed=set()
        for x in r['selection']:
            check(x['seed'] not in observed);observed.add(x['seed'])
            check(len(x['strata'])==2 and {w for w,o in x['strata']}=={0,1})
            for w,o in x['strata']:cnt[w,o]+=1
        check(np.array_equal(cnt,r['stratum_counts']));check(cnt.sum()==256)
    f=pd.read_csv(ROOT/'decisions.csv');cm=pd.read_csv(ROOT/'context_metrics.csv');bounds=pd.read_csv(ROOT/'blind_bounds.csv');z=np.load(ROOT/'predictions.npz',allow_pickle=False);names=json.loads((ROOT/'prediction_names.json').read_text());models={p.stem:joblib.load(p) for p in sorted((ROOT/'models').glob('*.joblib'))}
    check(len(names)==26);check(len(f)==144*26*2*11);check(not f.duplicated(['seed','model','offset_index','width','goal_index']).any())
    count=0;pred_replay=0
    for split in ['ID','shape_OOD','combined_OOD']:
        for d in sets[split]:
            seed=int(d['seed']);Y=target(d);pred=z[str(seed)];check(pred.shape==(len(names),2,5,81,5));check(np.isfinite(pred).all())
            if seed==P['seed_ranges'][split][0]:
                p=predictions(d,models)
                for i,n in enumerate(names):
                    # Multi-threaded ExtraTrees sums floating point predictions in nondeterministic order.
                    check(np.allclose(p[n],pred[i],rtol=1e-13,atol=1e-13) if n.endswith('_trees') else np.array_equal(p[n],pred[i]));pred_replay+=2*5*81
            for j,off in enumerate(d['offsets']):
                gs=goals(off);k=0 if j==0 else 2;tol=.005 if j==0 else .003;actual=abs(Y[:,j,:,k,None]-gs);minimum=actual.min(axis=1);regret=actual-minimum[:,None,:]
                bb=bounds[(bounds.seed==seed)&(bounds.offset_index==j)].sort_values('goal_index')
                calc=regret.mean(axis=0).min(axis=0);check(np.allclose(bb.blind_lower_bound_m,calc,rtol=1e-12,atol=1e-14),len(bb))
                q=f[(f.seed==seed)&(f.offset_index==j)].copy()
                ni=np.array([names.index(n) for n in q.model]);w=q.width.to_numpy();g=q.goal_index.to_numpy();a=q.action_index.to_numpy()
                chosen=np.argmin(abs(pred[ni,w,j,:,k]-gs[g,None]),axis=1);check(np.array_equal(chosen,a),len(q))
                true_loss=actual[w,a,g];oracle=minimum[w,g]
                for col,val in [('error',true_loss),('oracle_error',oracle),('regret',true_loss-oracle),('success',true_loss<=tol),('work',Y[w,j,a,3]),('peak',Y[w,j,a,4])]:
                    check(np.allclose(q[col],val,rtol=1e-11,atol=1e-12),len(q))
                for n in [n for n in names if 'masked' in n]:
                    a0=q[(q.model==n)&(q.width==0)].sort_values('goal_index');a1=q[(q.model==n)&(q.width==1)].sort_values('goal_index')
                    check(np.array_equal(a0.action_index,a1.action_index));check(np.all((a0.regret.to_numpy()+a1.regret.to_numpy())/2>=calc-1e-11))
                count+=len(q)
                ix=[np.argmin(abs(d['actions']-a)) for a in [.06,.10,.14]]
                delta=Y[1,j,ix,2]-Y[0,j,ix,2]
                vals=np.mean(abs(pred[:,1,j,ix,2]-pred[:,0,j,ix,2]-delta[None,:]),axis=1)*1000
                # Advanced-indexing order checked by explicit model loop if needed.
                rr=cm[(cm.seed==seed)&(cm.offset_index==j)].set_index('model').loc[names]
                check(np.allclose(vals,rr.yaw_contrast_error_mm,rtol=1e-11,atol=1e-12),len(names))
    c=cm[(cm.split=='ID')&(cm.offset_index==2)].set_index(['model','seed'])
    delta=(c.loc['balanced_mlp','yaw_contrast_error_mm']-c.loc['paired_mlp','yaw_contrast_error_mm']).to_numpy()
    r=json.loads((ROOT/'results.json').read_text())['paired_contrasts']['ID/2/balanced_mlp_minus_paired_mlp']
    check(np.isclose(delta.mean(),r['mean']));check(np.allclose(t.interval(.95,len(delta)-1,loc=delta.mean(),scale=delta.std(ddof=1)/np.sqrt(len(delta))),r['ci']));check(np.isclose(ttest_1samp(delta,0).pvalue,r['p']))
    summary=dict(contexts=len(allids),rollouts=raw,steps=steps,checks=checks,exact_replays=replays,prediction_rows_replayed=pred_replay,decisions_recomputed=count,gpu=False)
    (ROOT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':main()
