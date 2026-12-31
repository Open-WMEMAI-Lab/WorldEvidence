"""Compare executed hard and soft guard arms on paired initial contexts."""
from pathlib import Path
import numpy as np,json
ROOT=Path(__file__).resolve().parent
rows=[]
for c in ['ID','parameter_ood','tether_ood','compound_ood']:
 root=ROOT/'run/episodes/guard'/c/'9600';x=[]
 for p in sorted((root/'hard_guard').glob('*.npz')):
  with np.load(p) as hard,np.load(root/'soft_guard'/p.name) as soft:
   assert np.array_equal(hard['params'],soft['params'])
   eq={k:bool(np.array_equal(hard[k],soft[k])) for k in ['actions','traces','stages','belief','guard_diagnostics']}
   x.append({'seed':int(p.stem),'array_exact':eq,'nonidentical_actions':int((hard['actions']!=soft['actions']).sum())})
 rows.append({'cohort':c,'episodes':len(x),'all_actions_and_trajectories_identical':all(y['array_exact']['actions'] and y['array_exact']['traces'] for y in x),'action_changes':sum(y['nonidentical_actions'] for y in x),'records':x})
(ROOT/'run/guard_equivalence.json').write_text(json.dumps(rows,indent=2)+'\n')
print([(r['cohort'],r['all_actions_and_trajectories_identical'],r['action_changes']) for r in rows])
