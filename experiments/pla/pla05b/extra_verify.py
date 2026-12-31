from nontrivial import *
from verify_analyze import check_trace,ci
def main():
    models=joblib.load(ROOT/'models.joblib')
    for m in models:m.n_jobs=1
    counts=0;replays=0;summ={}
    for prefix,qual,fn in [('extension',qualify,'extension_results.json'),('nontrivial',qualify2,'nontrivial_results.json')]:
        results=json.loads((ROOT/fn).read_text()); qs=json.loads((ROOT/'calibration.json').read_text());qs['policy_risk']=results['selected']
        for c in ['cal']+PROT['cohorts']:
            name=prefix+'_'+c
            d=dict(np.load(ROOT/f'{name}.npz'));p=dict(np.load(ROOT/f'{name}_pred.npz'))
            check_trace(d['trace'],d['y']);counts+=len(d['seed'])*33
            g,v,gi=qual(d);np.testing.assert_array_equal(g,p['goal']);np.testing.assert_array_equal(v,p['valid']);np.testing.assert_array_equal(gi,p['goalidx'])
            for i in [0,len(v)//2,len(v)-1]:
                b=bundle((int(d['seed'][i]),'ID' if c=='cal' else c));np.testing.assert_array_equal(d['trace'][i],b[-1]);replays+=33
                np.testing.assert_allclose(predict(models,d['state'][i],d['history'][i]),p['pred'][i],rtol=0,atol=1e-12)
            if c=='cal':
                for row in results['grid']:
                    computed=evaluate(d,p['pred'],g,v,row['q']);assert all(computed[k]==row[k] for k in computed)
                eligible=[x for x in results['grid'] if x['upper']<=.1]
                assert results['selected']==(max(eligible,key=lambda z:z['accepted'])['q'] if eligible else 1e9)
            else:
                assert all(evaluate(d,p['pred'],g,v,q)==results['cohorts'][c][a] for a,q in qs.items())
    for c in PROT['cohorts']:
        d=dict(np.load(ROOT/f'{c}.npz')); p=dict(np.load(ROOT/f'{c}_pred.npz'))['pred'];y=d['y'];idx=np.arange(len(y));zero=y[:,0,4]>0
        a=np.argmin(p[:,:,4],axis=1);actual=y[idx,a,4]>0;exact=(y[:,:,4]>0).all(1)
        summ[c]={'zero_risk':float(zero.mean()),'learned_minrisk':float(actual.mean()),'oracle_minrisk':float(exact.mean()),'learned_minus_zero_ci':ci(actual.astype(float)-zero)}
    out=dict(branches=counts,replayed_branches=replays,exploratory_fallback=summ)
    (ROOT/'extra_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
