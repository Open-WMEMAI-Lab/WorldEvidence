"""Validate PreplayWM-OOD source task specifications (CC BY 4.0).
Source revision: cd14112f9adcca4af9fe2e5caf6893c565f4214d."""
from pathlib import Path
import json,hashlib,itertools,numpy as np
R=Path(__file__).resolve().parent
source=R/'source';manifest=json.loads((source/'manifest.json').read_text());results=[];geometry=[]
for entry in manifest['suites']:
 p=source/entry['file'];d=json.loads(p.read_text());t=d['tasks'];cert=d['audit_certificate'];assert len(t)==entry['num_tasks']==50;assert d['env_id']==entry['env_id']
 full={json.dumps(x,sort_keys=True) for x in t};assert len(full)==len(t)
 record={'name':entry['name'],'env':d['env_id'],'axis':entry['ood_axis'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size,'count':len(t),'distinct_task_records':len(full),'publisher_certificate':cert}
 if 'ogbcube' in p.name:
  dist=np.array([np.linalg.norm(np.array(a['start_cube_pos'])-a['goal_cube_pos']) for a in t])
  record['cube_goal_displacement_m']={'min':float(dist.min()),'median':float(np.median(dist)),'max':float(dist.max())}
  if 'wall' in p.name:
   hits={}
   for name,r in [('start_cube_pos',.020),('start_eff_pos',.025)]:
    c=0
    for a in t:
     q=np.array(a[name]);n=np.array(a['bar_normal']);n=n/(np.linalg.norm(n)+1e-8);tan=np.array([-n[1],n[0]]);rel=q[:2]-a['bar_center'];c+=int(abs(rel@tan)<a['half_len']+r and abs(rel@n)<a['half_thick']+r and q[2]<a['z_max'])
    hits[name]=c
   record['cube_wrapper_start_overlap_count']=hits
  record['mass_multipliers']=sorted(set(a.get('mass_mult',1) for a in t))
 if 'reacher' in p.name:
  dg=np.array([np.arctan2(np.sin(np.array(a['goal_qpos'])-a['start_qpos']),np.cos(np.array(a['goal_qpos'])-a['start_qpos'])) for a in t])
  record['first_joint_displacement_deg']={'min':float(np.degrees(abs(dg[:,0]).min())),'max':float(np.degrees(abs(dg[:,0]).max()))}
  record['damping_multiplier']=sorted(set(a.get('damping_mult',1) for a in t))
 if 'pusht' in p.name:
  dist=np.array([np.linalg.norm(np.array(a['start_state'])[2:4]-np.array(a['goal_state'])[2:4]) for a in t]);record['block_goal_translation_px']={'min':float(dist.min()),'median':float(np.median(dist))}
  record['mass_multipliers']=sorted(set(a.get('mass_mult',1) for a in t))
  if 'invisible' in p.name:
   hits=0
   for a in t:
    n=np.array(a['bar_normal']);n=n/(np.linalg.norm(n)+1e-8);tan=np.array([-n[1],n[0]]);rel=np.array(a['start_state'][:2])-a['bar_center']
    hits+=int(abs(rel@tan)<a['half_len']+15 and abs(rel@n)<a['half_thick']+15)
   record['pusht_wrapper_agent_start_overlap_count']=hits
 results.append(record)
assert len(results)==13 and sum(r['count'] for r in results)==650
out={'source_revision':'cd14112f9adcca4af9fe2e5caf6893c565f4214d','suites':13,'total_cases':650,'manifest_sha256':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),'records':results,'limitations':'Independent record/schema/geometry checks; publisher certificate of train/test independence is not itself independently verified. No full physics, control or planning runs in this script.'}
(R/'suite_audit.json').write_text(json.dumps(out,indent=2))
print('PASS 13 suites, 650 actual publisher records; all per-suite task records distinct.')
