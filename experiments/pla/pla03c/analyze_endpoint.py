import json,argparse
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE=Path(__file__).parent
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE/'results'/'endpoint_diagnostic');a=p.parse_args()
 rows=[]
 for f in sorted(a.root.glob('[0-9]*.json')):
    r=json.loads(f.read_text())
    with np.load(HERE/'paired_goals'/f"{r['seed']}.npz") as d:
      for branch,z in r['branches'].items():
        e=np.array(z['true_object_error']);np.testing.assert_allclose(e,np.linalg.norm(d[branch][:,-1,2:4]-d['goal_state'][2:4],axis=-1))
        for arm in ['combined','visual','proprio']:
          for mode in ['predicted','actual']:
            score=np.array(r['predicted_'+arm] if mode=='predicted' else z['actual_'+arm]);assert score.shape==(32,) and np.isfinite(score).all()
            i=int(np.argmin(score));rho=float(spearmanr(score,e).statistic)
            rows.append(dict(seed=r['seed'],branch=branch,arm=arm,mode=mode,selected_index=i,selected_error=float(e[i]),oracle_error=float(e.min()),regret=float(e[i]-e.min()),spearman=rho if np.isfinite(rho) else None))
 summary={}
 for arm in ['combined','visual','proprio']:
  summary[arm]={}
  for mode in ['predicted','actual']:
   rr=[r for r in rows if r['arm']==arm and r['mode']==mode]
   if rr:summary[arm][mode]={'n_rows':len(rr),'mean_regret':float(np.mean([r['regret'] for r in rr])),'mean_spearman':float(np.mean([r['spearman'] for r in rr if r['spearman'] is not None])) if any(r['spearman'] is not None for r in rr) else None}
 out={'complete_contexts':len({r['seed'] for r in rows}),'summary':summary,'rows':rows}
 (a.root/'analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
