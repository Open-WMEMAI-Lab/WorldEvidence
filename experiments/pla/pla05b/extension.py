from run import *
from scipy.stats import beta
def qualify(d):
    goals=d['goal'].copy();valid=np.zeros(len(goals),bool);goalidx=np.full(len(goals),-1)
    for i,s in enumerate(d['seed']):
        cand=np.flatnonzero(d['y'][i,:,4]<=0)
        if len(cand):
            j=int(np.random.default_rng(int(s)+818).choice(cand));goals[i]=d['y'][i,j,:2];valid[i]=True;goalidx[i]=j
    return goals,valid,goalidx
def evaluate(d,pred,goal,valid,q):
    a,ok=map(np.array,zip(*[choose(o,g,q) for o,g in zip(pred,goal)]))
    y=d['y'][np.arange(len(a)),a];risk=y[:,4]>0
    assert len(a)==len(valid)
    return dict(n=int(valid.sum()),accepted=int((ok&valid).sum()),unsafe_accepted=int((ok&risk&valid).sum()),unsafe_fallback=int((~ok&risk&valid).sum()),unsafe_actual=int((risk&valid).sum()),goal_success=int(((np.linalg.norm(y[:,:2]-goal,axis=1)<=.055)&~risk&valid).sum()),acceptance=float(ok[valid].mean()),actual_risk=float(risk[valid].mean()),safe_goal_success=float(((np.linalg.norm(y[:,:2]-goal,axis=1)<=.055)&~risk)[valid].mean()))
def main():
    models=joblib.load(ROOT/'models.joblib');qs=json.loads((ROOT/'calibration.json').read_text());prot=json.loads((ROOT/'extension_protocol.json').read_text())
    cal=gen('extension_cal',[(500000+i,'ID') for i in range(200)]);pc=getpred(models,cal);g,v,gi=qualify(cal)
    np.savez_compressed(ROOT/'extension_cal_pred.npz',pred=pc,goal=g,valid=v,goalidx=gi)
    grid=[]
    for q in prot['policy_threshold_grid']:
        row=evaluate(cal,pc,g,v,q);n=row['accepted'];k=row['unsafe_accepted']
        u=float(beta.ppf(1-.05/len(prot['policy_threshold_grid']),k+1,n-k)) if 0<=k<n else 1.
        grid.append(dict(q=q,upper=u,**row))
    elig=[x for x in grid if x['upper']<=.1];selected=max(elig,key=lambda z:z['accepted'])['q'] if elig else 1e9
    qs['policy_risk']=selected
    results=dict(grid=grid,selected=selected,cohorts={})
    for c in PROT['cohorts']:
        d=gen('extension_'+c,[(600000+i,c) for i in range(100)]);p=getpred(models,d);g,v,gi=qualify(d)
        np.savez_compressed(ROOT/('extension_'+c+'_pred.npz'),pred=p,goal=g,valid=v,goalidx=gi)
        results['cohorts'][c]={k:evaluate(d,p,g,v,q) for k,q in qs.items()}
        print(c,results['cohorts'][c],flush=True)
    (ROOT/'extension_results.json').write_text(json.dumps(results,indent=2));print('selected',selected,flush=True)
if __name__=='__main__':main()
