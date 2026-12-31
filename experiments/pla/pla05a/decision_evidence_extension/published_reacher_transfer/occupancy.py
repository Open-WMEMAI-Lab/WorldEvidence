"""Post-specified hold occupancy diagnostics from frozen native observations."""
import json,pathlib
import numpy as np
from scipy.stats import t
P=pathlib.Path(__file__).resolve().parent
rr=json.loads((P/'test'/'receipt.json').read_text()); rows=[]
def ci(x):
 x=np.asarray(x);m=x.mean();w=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(m),float(m-w),float(m+w)]
for r in rr['rows']:
 a=np.load(P/'test'/r['file']);d=np.linalg.norm(a['obs'][92:,4:],axis=1)
 row={k:r[k] for k in ('seed','condition','arm')}
 for radius,name in [(.025,'native25'),(.015,'strict15')]:
  mask=d<=radius
  row.update({name+'_occupancy':float(mask[1:].mean()),name+'_continuous_9points':float(mask.all()),name+'_terminal':float(mask[-1]),name+'_prehold':float(mask[0])})
 rows.append(row)
keys=[k for k in rows[0] if k not in ('seed','condition','arm')]; results={}
for cond in ('nominal','damping_ood','compound_ood'):
 g={a:[r for r in rows if r['condition']==cond and r['arm']==a] for a in ('endpoint','hold_only','joint')}
 results[cond]={a:{k:float(np.mean([r[k] for r in g[a]])) for k in keys} for a in g}
 results[cond]['paired']={f'{a}-{b}':{k:ci(np.array([r[k] for r in g[a]])-np.array([r[k] for r in g[b]])) for k in keys} for a,b in [('joint','endpoint'),('joint','hold_only')]}
d=dict(note='Post-specified diagnostic. Native goal reward radius 0.025m (target radius 0.015m plus fingertip radius 0.010m); strict target-center radius 0.015m, without fingertip radius. Occupancy over all 8 native post-step observations; continuous_9points also requires zero-control onset and all 8 native integration observations. Not continuous-time interpolation.',results=results,rows=rows)
(P/'hold_occupancy.json').write_text(json.dumps(d,indent=2))
for cond,g in results.items():
 print(cond)
 for a in ('endpoint','hold_only','joint'):print(a,g[a])
 print('joint-endpoint',g['paired']['joint-endpoint']);print('joint-hold_only',g['paired']['joint-hold_only'])
