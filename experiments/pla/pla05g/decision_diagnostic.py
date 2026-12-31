"""Analyze replay-induced branch choices after data collection using observed endpoints and replay errors."""
import json,pathlib,numpy as np
R=pathlib.Path(__file__).resolve().parent
sel=json.loads((R/'selection.json').read_text());rec=[]
for c in sel:
 group=c['samples'];ids=[r['sample_id'] for r in group]
 source=np.stack([np.load(R/'data'/r['path'])['observation.state'][-1,:3] for r in group]).astype(np.float64)
 for mode in ['replay','replay_refresh']:
  end=np.stack([np.load(R/'results'/mode/f'{i:05d}.npz')['q'][-1,:3] for i in ids]).astype(np.float64)
  err=np.linalg.norm(end-source,axis=1)
  # Treat each observed branch endpoint as an actuator-position goal, separate from task or object success.
  for j,g in enumerate(source):
   true=np.linalg.norm(source-g,axis=1);est=np.linalg.norm(end-g,axis=1);chosen=int(est.argmin())
   # A valid retrospective certificate for the chosen action within finite menu:
   # estimated upper cost of chosen <= estimated lower cost of every other candidate.
   other=np.delete(est-err,chosen)
   certificate=bool(est[chosen]+err[chosen] <= max(float(other.min()),0.0))
   if certificate: assert true[chosen] <= true.min()+1e-12
   rec.append({'context':c['context']['context_id'],'task':c['context']['task_id'],'mode':mode,'goal_sample':ids[j],'chosen_sample':ids[chosen],'regret_mm':float(1000*(true[chosen]-true.min())),'nonoptimal':bool(true[chosen]>true.min()+1e-9),'retrospective_certificate':certificate})
(R/'results/decision_diagnostic.json').write_text(json.dumps(rec,indent=2))
for mode in ['replay','replay_refresh']:
 x=[r for r in rec if r['mode']==mode]; print(mode,'N',len(x),'nonoptimal',sum(r['nonoptimal'] for r in x),'mean regret mm',np.mean([r['regret_mm'] for r in x]),'certified retrospectively',sum(r['retrospective_certificate'] for r in x))
