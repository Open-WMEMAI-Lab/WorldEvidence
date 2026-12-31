import json
from pathlib import Path
import numpy as np
from scipy.stats import t
R=Path(__file__).parent
def ci(x):
 m=x.mean();h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(m),float(m-h),float(m+h)]
out={}
for c in ['ID','parameter','tether','weak_pad']:
 rows={}
 for a in ['robust','nominal','adaptive','exact']:
  s=np.array([np.load(p)['stages'] for p in sorted((R/'bank_closed'/c/a).glob('*.npz'))]);rows[a]=[s[:,:,3].mean(1),s[:,:,2].any(1).astype(float)]
 out[c]={'robust_minus_nominal_stage':ci(rows['robust'][0]-rows['nominal'][0]),'robust_minus_nominal_risk':ci(rows['robust'][1]-rows['nominal'][1]),'robust_minus_adaptive_stage':ci(rows['robust'][0]-rows['adaptive'][0]),'robust_minus_adaptive_risk':ci(rows['robust'][1]-rows['adaptive'][1]),'zero_event_one_sided_95_upper_per_12':1-.05**(1/12)}
contacts=0
for root in ['closed','allocation_closed','bank_closed','collection']:
 for f in (R/root).rglob('*.npz'):
  with np.load(f) as d:contacts+=int(d['traces'][:,:,9].sum())
result={'paired_bank':out,'actual_contact_microstep_pairs':contacts,'offline_state_world_evaluations':1700,'offline_first_action_branches':11900,'offline_backup_tail_branches':47600,'offline_macro_integrations':154700,'offline_microsteps':6188000,'actual_closed_and_collection_microsteps':1589760,'actual_macro_integrations':39744,'data_and_actual_execution_microsteps':7777760,'privileged_and_model_bank_planning_macro_integrations':870912,'separate_planning_microsteps':34836480}
(R/'aggregate.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
