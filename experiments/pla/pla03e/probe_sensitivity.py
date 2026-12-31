"""Supplemental balanced coordinate readout: frozen primary remains untouched."""
from analyze import *
EXT=HERE/'calibration_extension'
def main():
 cals=[(HERE,P['calibration_seeds'],'T'),(EXT,json.loads((EXT/'protocol.json').read_text())['calibration_seeds'],'I')]
 xs=[];ys=[];ids=[]
 for root,seeds,shape in cals:
  for s in seeds:
   d=read(root/'data',s);n=read(root/'native',s)
   assert str(d['shape'])==shape and str(n['data_sha256'])==digest(root/'data'/f'{s}.npz')
   ids.append(s);v=n['actual_visual'];xs.append(v.reshape(-1,v.shape[-1]));ys.append(d['query_state'][:,:,::5,2:4].reshape(-1,2))
 assert len(ids)==len(set(ids)) and not set(ids)&set(P['test_seeds'])
 model=ridge(np.concatenate(xs),np.concatenate(ys));np.savez_compressed(HERE/'results/balanced_coordinate_probe.npz',**dict(zip(['mean','scale','coef','target_mean'],model)))
 rows=[]
 for s in P['test_seeds']:
  d=read(HERE/'data',s);n=read(HERE/'native',s)
  assert str(n['data_sha256'])==digest(HERE/'data'/f'{s}.npz')
  f=pred(model,n['predicted_visual'][...,-1,:]);t=d['query_state'][:,:,-1,2:4]
  r={'seed':s,'shape':str(d['shape']),'coordinate_probe_actual_mse':float(np.mean((pred(model,n['actual_visual'][...,-1,:])-t)**2))}
  for M,key in [(matrix(f,t),'coordinate_endpoint'),(matrix(diffs(f),diffs(t)),'coordinate_action_effect')]:contrast_rows(M,d['phase_regime'],r,key)
  rows.append(r)
 res={'calibration_seeds':ids,'n_calibration':len(ids),'n_test':len(rows),'summary':{k:summary([r[k] for r in rows]) for k in rows[0] if k not in ['seed','shape']},'rows':rows}
 (HERE/'results/balanced_probe_sensitivity.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
 for k in ['coordinate_probe_actual_mse','coordinate_action_effect_swapped_actions_minus_matched','coordinate_endpoint_swapped_actions_minus_matched','coordinate_action_effect_current_regime_gain','coordinate_action_effect_previous_regime_gain','coordinate_action_effect_update_selectivity']:
  print(k,res['summary'][k]['mean'],res['summary'][k]['ci95'])
if __name__=='__main__':main()
