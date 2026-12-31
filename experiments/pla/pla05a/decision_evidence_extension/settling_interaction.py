"""Paired mechanism interaction and same-optimum diagnostic from locked test outputs."""
from pathlib import Path
import json,argparse
import numpy as np
from scipy.stats import t
from settling_evidence import P,ARMS
def interval(x):
    x=np.asarray(x);mu=x.mean(0);half=t.ppf(.975,len(x)-1)*x.std(0,ddof=1)/np.sqrt(len(x))
    return {'n':len(x),'mean':np.asarray(mu).tolist(),'low':np.asarray(mu-half).tolist(),'high':np.asarray(mu+half).tolist()}
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);q=a.parse_args()
    rows=[];neg=[];different=[]
    for seed in P['test_seeds']:
        r=[]
        for dom in P['domains']:
            with np.load(q.out/'episodes'/dom/f'{seed}.npz') as z:
                tc=z['true_cost'];ch=z['selected'];opt=tc.min(1);reg=np.take_along_axis(tc[None,:,:],ch[:,:,None],axis=2).squeeze(-1)-opt[None,:]
                # 4 arms x 4 goals; matched same-optimal candidate sets, defined from native outcomes only.
                r.append((reg,np.isclose(tc,opt[:,None],atol=1e-10,rtol=0)))
        common=(r[0][1]&r[1][1]).any(1)
        # Difference in paired settling-prewait and settling-interleaved regret across mechanism.
        a,b=r[0][0],r[1][0];d=(b[3]-b[1:3])-(a[3]-a[1:3]);rows.append(d.mean(1))
        # goal-level subgroup average per context, conditional on shared optimum.
        for mask,acc in [(common,neg),(~common,different)]:
            if mask.any():acc.append({'n_goals':int(mask.sum()),'delta_tether':(b[3,mask][None,:]-b[1:3][:,mask]).mean(1).tolist(),'delta_cylinder':(a[3,mask][None,:]-a[1:3][:,mask]).mean(1).tolist()})
    out={'metrics':['settling_minus_prewait','settling_minus_interleaved'],'interaction_tether_minus_cylinder':interval(rows),'same_optimum':{'context_count':len(neg),'goal_count':sum(x['n_goals'] for x in neg)},'different_optimum':{'context_count':len(different),'goal_count':sum(x['n_goals'] for x in different)}}
    for name,v in [('same_optimum',neg),('different_optimum',different)]:
        if len(v)>1:
            out[name]['tether']=interval([x['delta_tether'] for x in v]);out[name]['cylinder']=interval([x['delta_cylinder'] for x in v])
    (q.out/'mechanism_interaction.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
