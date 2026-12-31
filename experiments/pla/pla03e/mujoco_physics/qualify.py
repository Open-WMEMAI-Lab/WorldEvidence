"""Qualify terminal endpoints from integrated joint positions."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).parent;P=json.loads((HERE/'protocol.json').read_text())
rows=[]
for seed in P['test_seeds']:
    with np.load(HERE/'data'/f'{seed}.npz') as z:
      np.testing.assert_allclose(z['factors'],z['physics_receipts'],atol=1e-12)
      for k in ['query','support']:
        q=z[k+'_qpos'][:,:,0];np.testing.assert_array_equal(q,np.broadcast_to(q[0,0],q.shape));assert np.isfinite(z[k+'_qpos']).all()
      q=z['query_qpos'][:,:,-1,2:4];s=z['support_qpos'][:,:,-1,2:4]
      row={'seed':seed,'support_action_shift_m':float(np.linalg.norm(s[:,0]-s[:,1],axis=-1).mean()),'query_contact_fraction':float((z['query_contacts'].sum(-1)>0).mean()),'support_contact_fraction':float((z['support_contacts'].sum(-1)>0).mean()),'max_final_xpos_qpos_lag_m':float(np.max(abs(z['query_qpos'][:,:,-1,2:5]-z['query_xyz'][:,:,-1])))}
      for name,bit in [('mass',4),('friction',2),('damping',1)]:
        row[name+'_endpoint_shift_m']=float(np.mean([np.linalg.norm(q[r]-q[r^bit],axis=-1).mean() for r in range(8) if not r&bit]))
      rows.append(row)
out={'note':'Use raw integrated free-joint qpos endpoint. Native mj_step derived xpos can lag final qpos one integration step; original xyz-based logs preserved, authoritative qualification recomputed from qpos after detecting lag. No changed runs or seed exclusion.','n':len(rows),'physical_test_trajectories':len(rows)*8*6,'mean':{k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='seed'},'rows':rows}
(HERE/'qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))
