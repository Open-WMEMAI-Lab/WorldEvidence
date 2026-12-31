"""Collect completed and incomplete source-case arms separately. Verify stored native replay records; --replay independently executes the stored actions without policy inference."""
import argparse,hashlib,json,pathlib,zipfile
import numpy as np
import run_recurrence as r
P=argparse.ArgumentParser()
P.add_argument('--out',required=True)
P.add_argument('--replay',action='store_true')
args=P.parse_args()
base=pathlib.Path('.');out=pathlib.Path(args.out);out.mkdir(exist_ok=True)
allrows={};raw={};complete=[];qualification=[];failed=[]
for i in range(14,50):
 folder=base/f'geometry_confirm_case_{i}'
 cf=folder/'complete.json';pf=folder/'partial.json'
 if not cf.exists() and not pf.exists():
  if (base/f'geometry_confirm_case_{i}.log').exists():failed.append(i)
  continue
 p=cf if cf.exists() else pf
 try: z=json.loads(p.read_text())
 except json.JSONDecodeError:continue
 assert z['qualification_max_abs']<1e-7
 qualification.append(z['qualification_max_abs'])
 for x in z['rows']:
  k=(i,x['schedule'],x['method'])
  assert x['case']==i and k not in allrows
  a=folder/f'{i:02d}-{x["schedule"]}-{x["method"]}.npz'
  b=a.read_bytes();assert hashlib.sha256(b).hexdigest()==x['sha256']
  from_raw=r.metrics(dict(np.load(a)))
  assert all(abs(float(v)-float(x[f]))<1e-12 for f,v in from_raw.items()),(k,from_raw,x)
  allrows[k]=x;raw[k]=a
 if cf.exists():
  assert len(z['rows'])==24 and {(x['schedule'],x['method']) for x in z['rows']}=={(s,m) for s in ('publisher_values','unseen_values','reverse','static') for m in r.METHODS}
  complete.append(i)
selected=[k for k in sorted(allrows) if k[0] in complete]
if args.replay:
 for k in sorted(raw):
  a=np.load(raw[k]);actual=r.replay_case(k[0],k[1],a['actions']);assert np.array_equal(actual,a['path']),k
summary={'status':'complete frozen confirmatory cohort' if len(complete)==36 else 'partial frozen confirmatory cohort','completed_cases':complete,'pending_case_ids':sorted(set(range(14,50))-set(complete)),'complete_matched_arms':len(selected),'partial_valid_arms':len(allrows)-len(selected),'total_valid_arms':len(allrows),'native_control_steps':160*len(allrows),'per_run_exact_replay_controls':160*len(allrows),'additional_independent_replay_controls':160*len(allrows) if args.replay else 0,'max_qualification_abs':max(qualification,default=None),'metrics_recomputed_from_raw_arms':len(allrows),'rows':[allrows[k] for k in selected],'partial_rows':[allrows[k] for k in sorted(allrows) if k[0] not in complete]}
(out/'receipt.json').write_text(json.dumps(summary,indent=2))
stats={}
if complete:
 rng=np.random.default_rng(20261226)
 b=rng.integers(0,len(complete),(4000,len(complete)))
 fields=('terminal','success','sustained','recovery','recurrence_mean_error','damping_mae','controller_action_effort')
 for k in ('publisher_values','unseen_values','reverse','static'):
  methods={m:np.array([[allrows[(i,k,m)][f] for f in fields] for i in complete]) for m in r.METHODS}
  contrast={}
  for first,second in [('recent','nominal'),('recurrent','reset'),('recurrent','recent'),('no_probe_evidence','recurrent')]:
   diff=methods[first]-methods[second]
   contrast[f'{first}_minus_{second}']={f:{'mean':float(diff[:,j].mean()),'paired_ci95':np.quantile(diff[b,j].mean(1),[.025,.975]).tolist()} for j,f in enumerate(fields)}
  stats[k]={'n_cases':len(complete),'means':{m:dict(zip(fields,a.mean(0).tolist())) for m,a in methods.items()},'paired_contrasts':contrast}
(out/'paired_summary.json').write_text(json.dumps(stats,indent=2))
# Immutable package snapshot; includes every verified arm, even incomplete source-case group.
zip_path=base/(out.name+'.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(pathlib.Path('recurrence_study').rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(p))
 for key in sorted(raw):z.write(raw[key],'raw/'+raw[key].name)
 for p in out.iterdir():
  if p.is_file():z.write(p,str(p))
 for i in range(14,50):
  folder=base/f'geometry_confirm_case_{i}'
  if folder.is_dir():
   for n in ('complete.json','partial.json'):
    q=folder/n
    if q.is_file():z.write(q,str(q))
   log=base/f'geometry_confirm_case_{i}.log'
   if log.exists():z.write(log,str(log))
print(json.dumps({k:v for k,v in summary.items() if k not in ('rows','partial_rows')},indent=2))
print(zip_path,zip_path.stat().st_size,hashlib.sha256(zip_path.read_bytes()).hexdigest())
