from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent;v=json.loads((D/'verification.json').read_text());assert v['status']=='PASS' and v['verified_episodes']==100 and len(v['paired_cases'])==50
rs={(r['case'],r['blocked']):r for r in v['details']};rng=np.random.default_rng(20261225);boot=rng.integers(0,50,(10000,50));out={}
for key in ['terminal_success','ever_success','sustained_final10','terminal_joint_position_error_px','barrier_hits']:
 a=np.array([rs[(i,False)][key] for i in range(50)],float);b=np.array([rs[(i,True)][key] for i in range(50)],float);d=b-a
 out[key]={'nominal_mean':float(a.mean()),'source_ood_mean':float(b.mean()),'paired_ood_minus_nominal':float(d.mean()),'paired_case_bootstrap_95pct':np.quantile(d[boot].mean(1),[.025,.975]).tolist(),'n_pairs':50}
(D/'PAIRED_SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
