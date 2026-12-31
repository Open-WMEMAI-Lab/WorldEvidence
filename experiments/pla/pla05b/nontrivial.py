from extension import *
def qualify2(d):
    goals=d['goal'].copy();valid=np.zeros(len(goals),bool);goalidx=np.full(len(goals),-1)
    for i,s in enumerate(d['seed']):
        cand=np.flatnonzero((d['y'][i,:,4]<=0)&(np.linalg.norm(d['y'][i,:,:2]-d['y'][i,0,:2],axis=1)>.065))
        if len(cand):
            j=int(np.random.default_rng(int(s)+818).choice(cand));goals[i]=d['y'][i,j,:2];valid[i]=True;goalidx[i]=j
    return goals,valid,goalidx
def main():
    models=joblib.load(ROOT/'models.joblib');qs=json.loads((ROOT/'calibration.json').read_text());prot=json.loads((ROOT/'extension_protocol.json').read_text())
    cal=gen('nontrivial_cal',[(700000+i,'ID') for i in range(300)]);pc=getpred(models,cal);g,v,gi=qualify2(cal)
    np.savez_compressed(ROOT/'nontrivial_cal_pred.npz',pred=pc,goal=g,valid=v,goalidx=gi)
    grid=[]
    for q in prot['policy_threshold_grid']:
        row=evaluate(cal,pc,g,v,q);n=row['accepted'];k=row['unsafe_accepted']
        u=float(beta.ppf(1-.05/len(prot['policy_threshold_grid']),k+1,n-k)) if 0<=k<n else 1.
        grid.append(dict(q=q,upper=u,**row))
    elig=[x for x in grid if x['upper']<=.1];selected=max(elig,key=lambda z:z['accepted'])['q'] if elig else 1e9
    qs['policy_risk']=selected
    results=dict(grid=grid,selected=selected,cohorts={},cal_qualified=int(v.sum()))
    for c in PROT['cohorts']:
        d=gen('nontrivial_'+c,[(800000+i,c) for i in range(200)]);p=getpred(models,d);g,v,gi=qualify2(d)
        np.savez_compressed(ROOT/('nontrivial_'+c+'_pred.npz'),pred=p,goal=g,valid=v,goalidx=gi)
        results['cohorts'][c]={k:evaluate(d,p,g,v,q) for k,q in qs.items()}
        print(c,results['cohorts'][c],flush=True)
    (ROOT/'nontrivial_results.json').write_text(json.dumps(results,indent=2));print('selected',selected,flush=True)
if __name__=='__main__':main()
