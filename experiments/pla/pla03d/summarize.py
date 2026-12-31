"""Compute paired summaries of secondary endpoints from fixed model outputs."""
from pathlib import Path
import json,numpy as np
from analyze import summary
HERE=Path(__file__).parent
out={}
for name,root in [('mass_damping',HERE),('friction_damping',HERE/'friction_extension')]:
 j=json.loads((root/'results'/'analysis.json').read_text());s=j['summary']
 d={}
 for prefix in ['regret','probe']:
  for k in ['frozen','crossed','action_permuted','damping_cross']:
   a=prefix+'_'+k;b=prefix+'_correct'
   d[a+'_minus_correct']=summary(np.array(s[a]['context_values'])-np.array(s[b]['context_values']))
 for factor in [('mass' if name=='mass_damping' else 'friction'),'damping']:
  for metric in ['latent','physical']:
   energy=s[f'{factor}_true_{metric}_energy']['mean']
   gain=s[f'{factor}_{metric}_contrast_gain']['mean']
   d[f'{factor}_{metric}_contrast_gain_fraction']=gain/energy if energy else None
 out[name]=d
(HERE/'results'/'supplementary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
for name,d in out.items():
 print(name)
 for k,v in d.items():print(k, (round(v['mean'],6),np.round(v['ci95'],6).tolist()) if isinstance(v,dict) else v)
