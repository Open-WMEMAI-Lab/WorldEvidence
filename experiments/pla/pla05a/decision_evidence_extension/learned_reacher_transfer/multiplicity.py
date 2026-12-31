"""Holm sensitivity check over the eight primary joint-versus-single-objective contrasts."""
from pathlib import Path
import json,numpy as np
from scipy.stats import ttest_1samp
P=Path(__file__).resolve().parent;r=json.loads((P/'test'/'receipt.json').read_text())
out=[]
for c in r['results']:
 for b in ('learned_endpoint','learned_hold'):
  a='learned_joint'
  g={x:sorted([i for i in r['rows'] if i['arm']==x and i['condition']==c],key=lambda i:i['seed']) for x in (a,b)}
  d=np.array([x['maxhold_mm']-y['maxhold_mm'] for x,y in zip(g[a],g[b])])
  out.append(dict(condition=c,a=a,b=b,mean_mm=float(d.mean()),p=float(ttest_1samp(d,0).pvalue)))
mx=0
for i,x in enumerate(sorted(out,key=lambda z:z['p'])):
 mx=max(mx,min(1,x['p']*(len(out)-i)));x['holm_p']=mx
(P/'multiplicity.json').write_text(json.dumps(out,indent=2)+'\n')
