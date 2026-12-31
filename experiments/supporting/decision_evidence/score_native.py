import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
H=Path(__file__).parent
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args();root=a.source
 assert digest(H/'native_decision_protocol.json')==(H/'native_decision_protocol.sha256').read_text().split()[0]
 cfg=json.loads((root/'protocol.json').read_text());assert digest(root/'protocol.json')==(root/'protocol_frozen.sha256').read_text().split()[0]
 seeds=cfg['test_seeds']; assert len(seeds)==48
 if any(not (root/'native'/f'{s}.npz').exists() for s in seeds):raise RuntimeError('Incomplete locked CPU cohort; do not score selectively.')
 rows=[]; per=[]
 for s in seeds:
  f=root/'data'/f'{s}.npz';d=np.load(f);n=np.load(root/'native'/f'{s}.npz');assert digest(f)==str(n['data_sha256'])
  seq=d['phase_regime'];xy=d['query_state'][:,:,-1,2:4].astype(float);agent=d['query_state'][:,:,-1,:2].astype(float)
  truth=n['actual_visual'][:,:,-1].astype(float).reshape(16,-1);prop=n['actual_proprio'][:,:,-1].astype(float).reshape(16,-1)
  assert len(truth)==len(prop)==16
  for phase,r in enumerate(seq):
   loss=np.linalg.norm(xy[r,:,None,:]-xy.reshape(1,16,2),axis=-1)
   regret=loss-loss.min(axis=0);assert (regret>=0).all()
   candidate=dict(frozen=n['frozen_visual'][:,-1],**{name:n['predicted_visual'][phase,k,:,-1] for k,name in enumerate(cfg['arms'])})
   propcand=dict(frozen=n['frozen_proprio'][:,-1],**{name:n['predicted_proprio'][phase,k,:,-1] for k,name in enumerate(cfg['arms'])})
   choices={}
   for method,features in candidate.items():choices['visual_'+method]=((features[:,None,:]-truth[None,:,:])**2).mean(-1).argmin(0)
   for method,features in propcand.items():choices['proprio_'+method]=((features[:,None,:]-prop[None,:,:])**2).mean(-1).argmin(0)
   choices['privileged_pusher_only']=np.linalg.norm(agent[r,:,None,:]-agent.reshape(1,16,2),axis=-1).argmin(0)
   choices['oracle']=regret.argmin(0)
   for method,ch in choices.items():
    rr=regret[ch,np.arange(16)]
    assert np.isfinite(rr).all()
    for goal in range(16):
     rows.append(dict(seed=s,phase=phase,regime=int(r),goal=goal,goal_regime=goal//4,chosen=int(ch[goal]),method=method,regret_px=float(rr[goal]),object_error_px=float(loss[ch[goal],goal]),oracle_error_px=float(loss[:,goal].min()),within_regime=bool(goal//4==r),correct_action_retrieval=bool(ch[goal]==goal%4)))
   for goal in range(16):
    rows.append(dict(seed=s,phase=phase,regime=int(r),goal=goal,goal_regime=goal//4,chosen=-1,method='uniform_expected',regret_px=float(regret[:,goal].mean()),object_error_px=float(loss[:,goal].mean()),oracle_error_px=float(loss[:,goal].min()),within_regime=bool(goal//4==r),correct_action_retrieval=None))
  print('SCORED',s,flush=True)
 with (H/'native_decision_rows.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 rng=np.random.default_rng(308998)
 for m in sorted({r['method'] for r in rows}):
  rr=[r for r in rows if r['method']==m];v=np.array([np.mean([r['regret_px'] for r in rr if r['seed']==s]) for s in seeds]);boot=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
  per.append(dict(method=m,contexts=len(v),mean_regret_px=float(v.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),zero_regret_fraction=float(np.mean([r['regret_px']<=1e-8 for r in rr])),mean_oracle_error_px=float(np.mean([r['oracle_error_px'] for r in rr])),context_values=v.tolist()))
 (H/'native_decision_summary.json').write_text(json.dumps(dict(status='complete exploratory',protocol_sha256=digest(H/'native_decision_protocol.json'),rows=len(rows),results=per),indent=2))
 print([(r['method'],r['mean_regret_px']) for r in per])
if __name__=='__main__':main()
