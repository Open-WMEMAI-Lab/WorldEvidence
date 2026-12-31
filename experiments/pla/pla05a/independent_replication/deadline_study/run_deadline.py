from pathlib import Path
import sys,os,json,argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from physics import make_model,start,state,switch
from native import macro
from replicate import context,SEQ,native_tracker,terminal_score
from verify import verify
P=json.loads((ROOT/'protocol.json').read_text())
def execute(job):
    out,seed,length,pause=job
    path=Path(out)/str(length)/'tether_ood'/'native_tracker'/f'{seed}.npz'
    if path.exists():return str(path)
    order,params,domain,init,goals=context(seed,'tether_ood')
    models=[make_model(x,domain) for x in params];m=models[SEQ[0]];d=start(m,init)
    actions=[];traces=[];stages=[]
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        risk=np.zeros(3,bool)
        for k in range(length):
            if k==length-pause:pre=state(d).copy()
            a=0 if k>=length-pause else native_tracker(m,d,g)
            tr,r=macro(m,d,a,True);traces.append(tr);actions.append(a);risk|=r
        s=state(d);_,ok=terminal_score(s,g);stages.append(np.r_[j,np.linalg.norm(s[:2]-g),np.linalg.norm(s[2:]),risk,ok,ok and not risk.any(),np.linalg.norm(s[:2]-pre[:2])])
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,initial=init,params=params,order=order,goals=goals,stages=stages,actions=actions,traces=traces,domain=domain,length=length,pause=pause)
    return str(path)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    jobs=[(out,s,x['macros_per_stage'],x['pause']) for x in P['original_report_conditions'] for s in P['seeds']]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:paths=list(ex.map(execute,jobs))
    with ProcessPoolExecutor(max_workers=a.workers) as ex:checks=list(ex.map(verify,map(Path,paths)))
    result={};arrays={}
    for length in (18,28,44):
        x=[]
        for path in sorted((out/str(length)/'tether_ood/native_tracker').glob('*.npz')):
            s=np.load(path)['stages'];x.append([s[:,7].mean(),s[:,7].all(),s[:,3:6].any()])
        x=np.array(x);arrays[length]=x;result[str(length)]=dict(episodes=len(x),safe_stage=float(x[:,0].mean()),safe_episode=float(x[:,1].mean()),risk_any=float(x[:,2].mean()),qualifies=bool(x[:,0].mean()>=.9))
    for l,r in [(28,18),(44,28)]:
        d=arrays[l]-arrays[r];mu=d.mean(0);hw=t.ppf(.975,11)*d.std(0,ddof=1)/np.sqrt(len(d))
        result[f'{l}_minus_{r}']={'mean':mu.tolist(),'ci95_low':(mu-hw).tolist(),'ci95_high':(mu+hw).tolist()}
    v={'episodes':len(checks),'macros':sum(x['macros'] for x in checks),'microsteps':sum(x['microsteps'] for x in checks),'python_checks':sum(x['python_macro_checks'] for x in checks),'exact_replay':True}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');(out/'verification.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps({'results':result,'verification':v},indent=2))
if __name__=='__main__':main()
