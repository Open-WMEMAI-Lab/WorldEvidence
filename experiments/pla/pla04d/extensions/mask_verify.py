"""Independent verification of the geometry-mask falsification."""
import json,subprocess
import numpy as np,pandas as pd
from mask_repair import R,data,P
from factorial import cfg
from contact import ROOT,model,initial,batch,N
from generate import table,PROBES,ACTIONS,GOALS
from evaluate import W
def main():
    for lock in ['mask_lock.sha256','mask_repair/model_lock.sha256']:
        subprocess.run(['sha256sum','-c',lock],cwd=ROOT,check=True)
    f=pd.read_csv(R/'evaluation.csv',dtype={'cell':str});f.cell=f.cell.str.zfill(2);ds=list(data());checks=0;replays=0
    def check(v,n=1):
        nonlocal checks
        assert bool(v),checks;checks+=n
    check(len(ds)==96);check(len(f)==46080);check(not f.duplicated(['seed','cell','bank','policy','old','current','goal']).any())
    for d in ds:
        seed=int(d['seed']);cell=str(d['cell']);g,p=cfg(seed,cell);check(np.array_equal(g,d['geometry']));check(np.array_equal(p,d['params']));tab=table(d)
        s=f[(f.seed==seed)&(f.cell==cell)];check(len(s)==480);c=s.current.to_numpy();pr=s.probe.to_numpy();a=s.action.to_numpy();goal=GOALS[s.goal.to_numpy()];ab=a==86;aa=np.minimum(a,85)
        xx=np.where(ab,tab['px'][c,pr],tab['x'][c,pr,aa]);pw=tab['pw'][c,pr];qw=np.where(ab,0,tab['w'][c,pr,aa]);pk=np.maximum(tab['pp'][c,pr],np.where(ab,0,tab['peak'][c,pr,aa]));risk=pk>25
        loss=np.where(ab,.04+.04*pw+.04*risk+np.maximum(0,xx-goal),abs(xx-goal)+.04*(pw+qw)+.04*risk)
        for k,v in [('loss',loss),('error',abs(xx-goal)),('probe_work',pw),('query_work',qw),('peak',pk),('success',(~ab)&(abs(xx-goal)<=.005)),('abstain',ab),('violation',risk),('weight',W[c^s.old.to_numpy()])]:
            check(np.allclose(s[k],v,rtol=1e-11,atol=1e-12),len(s))
        check(s.groupby(['bank','policy','old','goal']).probe.nunique().max()==1)
        if seed in [P['seeds'][0],P['seeds'][1]-1]:
            for code,(mass,fr) in enumerate(p):
                m=model(mass,fr,*g);st,w=initial(m);st,se,pw0,pp=batch(m,st,w,PROBES)
                check(np.array_equal(st,d['probe_state'][code]));check(np.array_equal(se,d['probe_sensor'][code]));replays+=5
                for pr in range(5):
                    ix=[0,20,43,85];ss,_,ww,pk=batch(m,st[pr,-1],np.zeros(m.nv),ACTIONS[ix]);check(np.array_equal(ss[:,-1],d['query_end'][code,pr,ix]));check(np.array_equal(ww,d['query_work'][code,pr,ix]));check(np.array_equal(pk,d['query_peak'][code,pr,ix]));replays+=4
    z=f[(f.bank=='mask')].sort_values(['seed','policy','old','current','goal'])
    for cell1,cell2 in [('00','10'),('01','11')]:
        a=z[z.cell==cell1];b=z[z.cell==cell2];check(np.array_equal(a[['probe','action']].to_numpy(),b[['probe','action']].to_numpy()))
    # independently compute paired primary diagnostic.
    v=f[f.policy=='task'].copy();v['wloss']=v.loss*v.weight
    b=v.groupby(['bank','seed','cell']).wloss.sum().unstack()/12
    effect=(b['10']-b['00']+b['11']-b['01'])/2
    diff=(effect.loc['original']-effect.loc['mask']).mean()*1000
    res=json.loads((R/'results.json').read_text());check(np.isclose(diff,res['effects']['original_minus_mask/task_loss/geometry']['mean_mm']))
    out=dict(checks_passed=checks,paired_blocks=24,physical_contexts=96,rollouts=96*4*5*87,integration_steps=96*4*5*87*N,physical_replays=replays,decision_records_recomputed=len(f),geometry_pair_masked_decisions_identical=True,gpu=False)
    (R/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
