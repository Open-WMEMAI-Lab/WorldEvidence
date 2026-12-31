"""Describe policy ranks from the released AnyRank CSVs at the reported evaluation scope."""
import csv,hashlib,json
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.stats import spearmanr
R=Path(__file__).resolve().parent
base=R/'AnyRank/data/irom_data/scores_for_ranking'
res={}
for task,names in [('towel',['pi05','pi0','v2_30demo','v2_half','v2_miss2']),('carrot',['pi05','v0_tip','v0_miss_grasp','v0_10demo'])]:
    scores={};digests={}
    for p in names:
        real=base/task/'real'/f'{p}.csv';wm=base/task/'wm'/f'{p}.csv'
        rows=list(csv.DictReader(real.open()))
        x=np.array([float(r['success']) for r in rows if r.get('success','').strip()!=''])
        provided=float(rows[0]['avg']);assert abs(x.mean()-provided)<.0001,(p,x.mean(),provided)
        a=list(csv.reader(wm.open()))
        means={a[i][6]:float(a[i][7]) for i in range(1,7)}
        for col in range(1,5):
            v=np.array([float(r[col]) for r in a[1:] if len(r)>col and r[col].strip()])
            label=a[col][6];assert abs(v.mean()-means[label])<.0001,(task,p,label,v.mean(),means[label])
        scores[p]={'real_n':len(x),'real_mean':float(x.mean()),'wm_means':means}
        for f in [real,wm]:digests[str(f.relative_to(base))]=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
    real=np.array([scores[p]['real_mean'] for p in names])
    comparisons={}
    for k in scores[names[0]]['wm_means']:
        sim=np.array([scores[p]['wm_means'][k] for p in names])
        inv=[];ties=[]
        for i,j in combinations(range(len(names)),2):
            a=real[i]-real[j];b=sim[i]-sim[j]
            if a*b < 0:inv.append([names[i],names[j]])
            if a*b == 0:ties.append([names[i],names[j]])
        comparisons[k]={'spearman_descriptive':float(spearmanr(real,sim).statistic),'mean_absolute_score_difference':float(abs(real-sim).mean()),'rank_inversions':inv,'ties':ties,'top_real':names[real.argmax()],'top_wm':names[sim.argmax()]}
    res[task]={'scores':scores,'comparisons':comparisons,'source_hashes':digests}
(R/'ir_data_audit.json').write_text(json.dumps(res,indent=2))
print(json.dumps({t:{'real_n':sum(x['real_n'] for x in y['scores'].values()),'variants':{k:[v['spearman_descriptive'],len(v['rank_inversions']),v['top_real']==v['top_wm']] for k,v in y['comparisons'].items()}} for t,y in res.items()},indent=2))
