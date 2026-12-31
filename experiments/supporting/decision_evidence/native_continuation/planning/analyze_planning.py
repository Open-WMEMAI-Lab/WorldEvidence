"""Verify native planning outputs and aggregate completed arms."""
import json,argparse,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import ttest_1samp
HERE=Path(__file__).parent
def objerr(s,g):return float(np.linalg.norm(s[2:4]-g[2:4]))
def angle(a,b):return abs((float(a)-float(b)+np.pi)%(2*np.pi)-np.pi)
def digest(f):
 with f.open('rb') as q:return hashlib.file_digest(q,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu-budget',action='store_true');p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
 cfg=json.loads((HERE/'protocol.json').read_text());assert digest(HERE/'protocol.json')==(HERE/'protocol_frozen.sha256').read_text().split()[0];assert digest(HERE/'targets.json')==cfg['targets_sha256']
 if a.gpu_budget:cfg.update(cfg['gpu_budget'])
 ts={r['seed']:r for r in json.loads((HERE/'targets.json').read_text())};seeds=cfg['gpu_test_seeds'] if a.gpu_budget else cfg['test_seeds'];arms=list(cfg['arms'])+['action_random','action_zero'];rows=[];missing=[];check=0
 for seed in seeds:
  for branch in cfg['branches']:
   for arm in arms:
    folder=HERE/'results'/'test'/str(seed)/branch/arm
    if not (folder/'result.json').exists():missing.append([seed,branch,arm]);continue
    r=json.loads((folder/'result.json').read_text());d=dict(np.load(folder/'evidence.npz',allow_pickle=False))
    assert r['seed']==seed and r['shape']==ts[seed]['shape'] and r['source_episode']==ts[seed]['episode'];check+=1
    assert np.all(np.isfinite(d['states'])) and len(d['states'])==r['raw_actions']+1 and len(d['actions'])==r['raw_actions'];check+=1
    assert np.isclose(objerr(d['states'][-1],d['goal']),r['final_object_error_px'],atol=1e-5) and np.isclose(angle(d['states'][-1,4],d['goal'][4]),r['final_object_angle_rad'],atol=1e-6);check+=1
    assert r['object_success']==bool(objerr(d['states'][-1],d['goal'])<20 and angle(d['states'][-1,4],d['goal'][4])<np.pi/9);check+=1
    expected=[]
    for j in range(r['raw_actions']):
     k='B' if branch=='reversal' and cfg['mechanism_switch_raw_steps'][0]<=j<cfg['mechanism_switch_raw_steps'][1] else 'A'
     expected.append([cfg['mechanisms'][k]['damping'],cfg['mechanisms'][k]['friction']])
    assert np.allclose(d['physics'][:,-2:],expected);check+=1
    rows.append(r)
 # for complete pairs check common goal/init across arms/branches.
 complete=[];check_pairs=0
 for seed in seeds:
  sub=[r for r in rows if r['seed']==seed]
  if len(sub)!=len(arms)*len(cfg['branches']):continue
  ref=None
  for r in sub:
   f=HERE/'results/test'/str(seed)/r['branch']/r['arm']/'evidence.npz';d=np.load(f)
   pair=np.r_[d['init'],d['goal']]
   if ref is None:ref=pair
   else:assert np.array_equal(ref,pair);check_pairs+=1
  complete.append(seed)
 if missing and not a.allow_partial:raise RuntimeError(f'{len(missing)} missing records; no full-cohort inference.')
 result={'status':'complete' if not missing else 'PARTIAL descriptive coverage only','n_contexts_expected':len(seeds),'n_contexts_complete':len(complete),'n_records_expected':len(seeds)*len(arms)*len(cfg['branches']),'n_records_completed':len(rows),'native_records_completed':sum(r['arm'] in cfg['arms'] for r in rows),'n_missing':len(missing),'missing':missing,'checks_passed':check+check_pairs,'rows':[{k:v for k,v in r.items() if k not in ['logs','native_records']} for r in rows]}
 if not missing:
  vals={}
  for arm in arms:
   for branch in cfg['branches']:
    rr=[r for r in rows if r['arm']==arm and r['branch']==branch]
    vals[f'{arm}_{branch}']={k:float(np.mean([r[k] for r in rr])) for k in ['final_object_error_px','object_success','native_success','raw_actions']}
  result['means']=vals;result['contrasts']={}
  for arm in ['adajepa','optta']:
   diff=[]
   for s in seeds:
    vals={(r['arm'],r['branch']):r['final_object_error_px'] for r in rows if r['seed']==s}
    diff.append((vals[arm,'reversal']-vals[arm,'stable'])-(vals['frozen','reversal']-vals['frozen','stable']))
   v=np.asarray(diff);rng=np.random.default_rng(307997);bs=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
   result['contrasts'][arm]={'mean':float(v.mean()),'ci95':np.quantile(bs,[.025,.975]).tolist(),'context_values':diff}
 (HERE/'planning_analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print({k:v for k,v in result.items() if k not in ['rows','missing']})
if __name__=='__main__':main()
