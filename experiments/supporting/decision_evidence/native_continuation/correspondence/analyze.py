"""Context-level paired analysis, fixed visual representation and independent coordinate probe."""
from pathlib import Path
import argparse,json,csv,itertools
import numpy as np
from previous_native_loader import digest
HERE=Path(__file__).parent;P=json.loads((HERE/'protocol.json').read_text())
ARMS=P['arms'];PAIRS=list(itertools.combinations(range(P['query_candidates']),2))
def read(root,s):
    with np.load(root/f'{s}.npz') as z:return {k:z[k] for k in z.files}
def ridge(x,y):
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64);m=x.mean(0);sd=x.std(0);sd=np.where(sd>1e-8,sd,1.)
    x=(x-m)/sd;ym=y.mean(0)
    w=np.linalg.solve(x.T@x+P['analysis']['ridge_alpha']*np.eye(x.shape[1]),x.T@(y-ym));return m,sd,w,ym
def pred(model,x):
    m,s,w,ym=model;return (np.asarray(x)-m)/s@w+ym
def summary(v):
    v=np.asarray(v,np.float64);rng=np.random.default_rng(P['analysis']['bootstrap_seed'])
    b=v[rng.integers(0,len(v),(P['analysis']['bootstrap_resamples'],len(v)))].mean(1)
    return {'n':len(v),'mean':float(v.mean()),'ci95':np.percentile(b,[2.5,97.5]).tolist(),'median':float(np.median(v)),'context_values':v.tolist()}
def diffs(x):return np.stack([x[...,i,:]-x[...,j,:] for i,j in PAIRS],axis=-2)
def matrix(f,t):
    # f: phase, arm, candidate, dimension; t: regime, candidate, dimension
    return ((f[:,:,None]-t[None,None])**2).mean(axis=(-1,-2))
def contrast_rows(M,sequence,rows,prefix):
    for k,name in enumerate(ARMS):rows[prefix+'_'+name]=float(np.mean([M[p,k,r] for p,r in enumerate(sequence)]))
    for k,name in enumerate(ARMS):
     if k!=1:rows[prefix+'_'+name+'_minus_matched']=float(np.mean([M[p,k,r]-M[p,1,r] for p,r in enumerate(sequence)]))
    stale=[];preserved=[];interaction=[];new_gain=[];old_gain=[]
    for p in [1,2]:
      r=int(sequence[p]);old=int(sequence[p-1]);bit=r^old
      assert bit in [1,2]
      stale_arm=3 if bit==1 else 4;preserved_arm=4 if bit==1 else 3
      stale.append(M[p,stale_arm,r]-M[p,1,r]);preserved.append(M[p,preserved_arm,r]-M[p,1,r])
      new_gain.append(M[p,0,r]-M[p,1,r]);old_gain.append(M[p,0,old]-M[p,1,old]);interaction.append(new_gain[-1]-old_gain[-1])
    rows[prefix+'_changed_factor_cross_minus_matched']=float(np.mean(stale))
    rows[prefix+'_preserved_factor_cross_minus_matched']=float(np.mean(preserved))
    rows[prefix+'_current_regime_gain']=float(np.mean(new_gain));rows[prefix+'_previous_regime_gain']=float(np.mean(old_gain))
    rows[prefix+'_update_selectivity']=float(np.mean(interaction))
    p=3;r=sequence[p]
    rows[prefix+'_return_pre_minus_matched']=float(M[p,0,r]-M[p,1,r])
    rows[prefix+'_return_reset_minus_carry']=float(M[p,5,r]-M[p,1,r])
    rows[prefix+'_return_equal_budget_minus_carry']=float(M[p,6,r]-M[p,1,r])
    rows[prefix+'_return_matched_minus_initial_matched']=float(M[3,1,r]-M[0,1,r])
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--native',type=Path,default=HERE/'native');p.add_argument('--out',type=Path,default=HERE/'results');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    xs=[];ys=[]
    for seed in P['calibration_seeds']:
      d=read(a.data,seed);n=read(a.native,seed);assert str(n['data_sha256'])==digest(a.data/f'{seed}.npz')
      v=n['actual_visual'];s=d['query_state'][:,:,::5,2:4]
      xs.append(v.reshape(-1,v.shape[-1]));ys.append(s.reshape(-1,2))
    model=ridge(np.concatenate(xs),np.concatenate(ys));np.savez_compressed(a.out/'coordinate_probe.npz',**dict(zip(['mean','scale','coef','target_mean'],model)))
    rows=[];raw=[]
    for seed in P['test_seeds']:
      if not (a.native/f'{seed}.npz').exists():continue
      d=read(a.data,seed);n=read(a.native,seed);assert str(n['data_sha256'])==digest(a.data/f'{seed}.npz')
      f=n['predicted_visual'][...,-1,:];t=n['actual_visual'][...,-1,:];truth=d['query_state'][:,:,-1,2:4];seq=d['phase_regime'];fxy=pred(model,f)
      L=matrix(f,t);E=matrix(diffs(f),diffs(t));PL=matrix(fxy,truth);PE=matrix(diffs(fxy),diffs(truth))
      # Fixed-menu goal target = true endpoint; choose by latent distance. No goals used to update.
      regret=np.zeros((4,len(ARMS),4));random=[]
      for r in range(4):
        err=np.linalg.norm(truth[r,None,:,:]-truth[r,:,None,:],axis=-1);random.append(err.mean())
        for p0 in range(4):
          for k in range(len(ARMS)):
            score=((f[p0,k,None]-t[r,:,None])**2).mean(-1);choice=score.argmin(-1)
            regret[p0,k,r]=err[np.arange(4),choice].mean()
      row={'seed':seed,'shape':str(d['shape'])}
      for matrix0,key in [(L,'latent_endpoint'),(E,'latent_action_effect'),(PL,'coordinate_endpoint'),(PE,'coordinate_action_effect'),(regret,'regret')]:
        contrast_rows(matrix0,seq,row,key)
      row['coordinate_probe_actual_mse']=float(np.mean((pred(model,t)-truth)**2))
      row['regret_random']=float(np.mean(random))
      fv=n['frozen_visual'][...,-1,:];row['frozen_latent_endpoint']=float(((fv[None]-t)**2).mean());row['frozen_latent_action_effect']=float(((diffs(fv)[None]-diffs(t))**2).mean())
      s=d['support_state'][:,:,:,-1,2:4];row['support_action_endpoint_shift_px']=float(np.linalg.norm(s[:,:,0]-s[:,:,1],axis=-1).mean())
      row['support_contact_fraction']=float((d['support_contacts'].sum(-1)>0).mean());row['query_contact_fraction']=float((d['query_contacts'].sum(-1)>0).mean())
      for fac,edges in [('damping',[(0,1),(2,3)]),('friction',[(0,2),(1,3)])]:
        row[fac+'_endpoint_shift_px']=float(np.mean([np.linalg.norm(truth[i]-truth[j],axis=-1).mean() for i,j in edges]))
        row[fac+'_physical_effect_energy']=float(np.mean([(truth[i]-truth[j])**2 for i,j in edges]))
        row[fac+'_support_endpoint_shift_px']=float(np.mean([np.linalg.norm(s[:,i]-s[:,j],axis=-1).mean() for i,j in edges]))
      row['action_pair_effect_energy']=float(np.mean(diffs(truth)**2))
      raw.append(dict(seed=seed,phase_regime=seq.tolist(),endpoint=L.tolist(),action_effect=E.tolist(),physical_endpoint=PL.tolist(),physical_effect=PE.tolist(),regret=regret.tolist(),update_delta_sq=n['update_delta_sq'].tolist(),losses=n['losses'].tolist(),update_counts=n['update_counts'].tolist()))
      rows.append(row)
    assert rows,'No test rows.'
    ss={k:summary([r[k] for r in rows]) for k in rows[0] if k not in ['seed','shape']}
    # Exact sign flip is a sensitivity under symmetric paired null, not randomized treatment allocation.
    x=np.asarray(ss['latent_action_effect_swapped_actions_minus_matched']['context_values']);signs=1-2*((np.arange(1<<len(x))[:,None]>>np.arange(len(x)))&1)
    exact=float(np.mean(np.abs((signs*x[None]).mean(1))>=abs(x.mean())-1e-15))
    res=dict(protocol_sha256=digest(HERE/'protocol.json'),coverage={'test_expected':len(P['test_seeds']),'test_completed':len(rows),'test_missing':sorted(set(P['test_seeds'])-{r['seed'] for r in rows}),'calibration':len(P['calibration_seeds']),'test_native_arms':len(rows)*4*len(ARMS),'test_scoring_cells':len(rows)*4*len(ARMS)*4*4,'test_native_gradient_updates':len(rows)*sum(sum(x) for x in raw[0]['update_counts'])},summary=ss,primary_signflip_sensitivity=exact,raw=raw)
    (a.out/'analysis.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    with (a.out/'metrics.csv').open('w') as f0:
      w=csv.DictWriter(f0,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for key in ['latent_action_effect_swapped_actions_minus_matched','latent_action_effect_changed_factor_cross_minus_matched','latent_action_effect_preserved_factor_cross_minus_matched','latent_action_effect_update_selectivity','latent_action_effect_return_reset_minus_carry','latent_action_effect_return_equal_budget_minus_carry','latent_endpoint_swapped_actions_minus_matched','coordinate_action_effect_swapped_actions_minus_matched','regret_swapped_actions_minus_matched','support_action_endpoint_shift_px','damping_endpoint_shift_px','friction_endpoint_shift_px','coordinate_probe_actual_mse']:
      print(key,ss[key]['mean'],ss[key]['ci95'])
    print('PRIMARY EXACT SIGNFLIP',exact,'COVERAGE',res['coverage'])
if __name__=='__main__':main()
