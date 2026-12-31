"""Verify paired supplementary outcomes, replay selected physics, independently recompute saved decisions."""
import json,subprocess
import numpy as np,pandas as pd
from contact import ROOT,model,initial,batch,N
from factorial import FP,CELLS,cfg,getdata
from generate import PROBES,ACTIONS,GOALS,table
from evaluate import W
def main():
    subprocess.run(['sha256sum','-c','factorial_lock.sha256'],cwd=ROOT,check=True)
    f=pd.read_csv(ROOT/'factorial.csv',dtype={'cell':str});f['cell']=f.cell.str.zfill(2);checks=0;replay=0;ds=list(getdata())
    def check(x,n=1):
        nonlocal checks
        assert bool(x),checks;checks+=n
    check(len(ds)==96);check(len(f)==82944);check(not f.duplicated(['seed','cell','bank','policy','old','current','goal']).any())
    for d in ds:
        seed=int(d['seed']);cell=str(d['cell']);g,p=cfg(seed,cell);check(np.array_equal(g,d['geometry']));check(np.array_equal(p,d['params']));check(np.isfinite(d['query_end']).all());tab=table(d)
        s=f[(f.seed==seed)&(f.cell==cell)];check(len(s)==864)
        c=s.current.to_numpy();pr=s.probe.to_numpy();a=s.action.to_numpy();goal=GOALS[s.goal.to_numpy()];ab=a==86;aa=np.minimum(a,85)
        xx=np.where(ab,tab['px'][c,pr],tab['x'][c,pr,aa]);pw=tab['pw'][c,pr];qw=np.where(ab,0,tab['w'][c,pr,aa]);pk=np.maximum(tab['pp'][c,pr],np.where(ab,0,tab['peak'][c,pr,aa]));risk=pk>25
        loss=np.where(ab,.04+.04*pw+.04*risk+np.maximum(0,xx-goal),abs(xx-goal)+.04*(pw+qw)+.04*risk)
        for k,v in [('loss',loss),('error',abs(xx-goal)),('probe_work',pw),('query_work',qw),('peak',pk),('success',(~ab)&(abs(xx-goal)<=.005)),('abstain',ab),('violation',risk),('weight',W[c^s.old.to_numpy()])]:
            check(np.allclose(s[k],v,rtol=1e-11,atol=1e-12),len(s))
        check(s.groupby(['bank','policy','old','goal']).probe.nunique().max()==1)
        if seed in [FP['seeds'][0],FP['seeds'][1]-1]:
            for code,(mass,fr) in enumerate(p):
                m=model(mass,fr,*g);st,w=initial(m);st,se,pw0,pp=batch(m,st,w,PROBES)
                check(np.array_equal(st,d['probe_state'][code]));check(np.array_equal(se,d['probe_sensor'][code]));replay+=5
                for pr in range(5):
                    ix=[0,20,43,85];ss,_,ww,pk=batch(m,st[pr,-1],np.zeros(m.nv),ACTIONS[ix]);check(np.array_equal(ss[:,-1],d['query_end'][code,pr,ix]));check(np.array_equal(ww,d['query_work'][code,pr,ix]));check(np.array_equal(pk,d['query_peak'][code,pr,ix]));replay+=4
    # Independently check all paired geometry/physics blocks.
    for seed in range(*FP['seeds']):
        a={str(d['cell']):d for d in ds if int(d['seed'])==seed}
        check(np.array_equal(a['00']['geometry'],a['01']['geometry']));check(np.array_equal(a['10']['geometry'],a['11']['geometry']));check(np.array_equal(a['00']['params'],a['10']['params']));check(np.array_equal(a['01']['params'],a['11']['params']))
    # Independent mean/interaction recomputation for MLP task.
    z=f[(f.bank=='mlp')&(f.policy=='task')].copy();z['wloss']=z.loss*z.weight;v=z.groupby(['seed','cell']).wloss.sum().unstack()/12
    result=json.loads((ROOT/'factorial_results.json').read_text())
    for name,x in [('physics',((v['01']-v['00'])+(v['11']-v['10']))/2),('geometry',((v['10']-v['00'])+(v['11']-v['01']))/2),('interaction',v['11']-v['01']-v['10']+v['00'])]:
        check(np.isclose(x.mean()*1000,result['effects'][f'mlp/task_loss/{name}']['mean_mm']))
    res=dict(checks_passed=checks,paired_blocks=24,physical_contexts=96,rollouts=96*4*5*87,integration_steps=96*4*5*87*N,physical_replays=replay,decision_records_recomputed=len(f),gpu=False)
    (ROOT/'factorial_verification.json').write_text(json.dumps(res,indent=2)+'\n');print(res,flush=True)
if __name__=='__main__':main()
