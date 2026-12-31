"""Frozen protocol analysis; context bootstrap, factorial contrasts, independent calibrated readouts."""
from pathlib import Path
import argparse,json,csv
import numpy as np
from previous_native_loader import digest
HERE=Path(__file__).parent;P=json.loads((HERE/'protocol.json').read_text())
def read(root,s):
    with np.load(root/f'{s}.npz') as z:return {k:z[k] for k in z.files}
def ridge(x,y):
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    m=x.mean(0);std=x.std(0);std=np.where(std>1e-8,std,1.)
    x=(x-m)/std;ym=y.mean(0);y0=y-ym
    w=np.linalg.solve(x.T@x+P['analysis']['ridge_alpha']*np.eye(x.shape[1]), x.T@y0)
    return m,std,w,ym
def pred(model,x):
    m,s,w,ym=model;return (np.asarray(x)-m)/s@w+ym
def mse(a,b):return float(np.mean((a-b)**2))
def summary(v):
    v=np.asarray(v,np.float64);rng=np.random.default_rng(P['analysis']['bootstrap_seed'])
    b=v[rng.integers(0,len(v),(P['analysis']['bootstrap_resamples'],len(v)))].mean(1)
    return dict(n=int(len(v)),mean=float(v.mean()),ci95=np.percentile(b,[2.5,97.5]).tolist(),median=float(np.median(v)),context_values=v.tolist())
def features(d,r,c):
    # Only observed numeric state and actions. Privileged compared to image-only native model.
    s=d['support_state'][r,::5];ds=s-s[0];ds[:,4]=(ds[:,4]+np.pi)%(2*np.pi)-np.pi
    sh=float(d['shape']=='I');sa=d['support_action'].reshape(-1,5,2).mean(1).ravel()
    sig=np.r_[ds[1:].ravel(),s[0,:4],np.sin(s[0,4]),np.cos(s[0,4]),sa,sh]
    qi=d['query_state'][0,c,0];qa=d['query_action'][c].reshape(-1,5,2).mean(1).ravel()
    q=np.r_[qi[:4],np.sin(qi[4]),np.cos(qi[4]),qi[5:],qa,sh]
    # Ridge regression with interaction features.
    mem=np.r_[q,sig,np.outer(sig,qa[:2]).ravel()]
    return sig,q,qa,mem
def contrast(L):
    return dict(correct=float(np.mean([L[1+r,r] for r in range(4)])),
      crossed=float(np.mean([L[1+(r^k),r] for r in range(4) for k in (1,2,3)])),
      friction_cross=float(np.mean([L[1+(r^2),r] for r in range(4)])),
      damping_cross=float(np.mean([L[1+(r^1),r] for r in range(4)])),
      both_cross=float(np.mean([L[1+(r^3),r] for r in range(4)])),
      action_permuted=float(np.mean([L[5+r,r] for r in range(4)])),frozen=float(np.mean(L[0])))
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--native',type=Path,default=HERE/'native');p.add_argument('--out',type=Path,default=HERE/'results');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    # Calibration fitting: no test rows included, no tuning using test outcomes.
    xs=[];ys=[];ids=[];bits=[];mem=[];st=[];act=[];dy=[]
    for seed in P['calibration_seeds']:
      d=read(a.data,seed);n=read(a.native,seed)
      assert str(n['data_sha256'])==digest(a.data/f'{seed}.npz')
      v=n['actual_visual'];s=d['query_state'][:,:,::5,2:4]
      xs.append(v.reshape(-1,v.shape[-1]));ys.append(s.reshape(-1,2))
      for r in range(4):
        ids.append(features(d,r,0)[0]);bits.append([r//2,r%2])
        for c in range(P['query_candidates']):
          _,q,u,m=features(d,r,c);mem.append(m);st.append(q);act.append(u)
          dy.append(d['query_state'][r,c,-1,2:4]-d['query_state'][r,c,0,2:4])
    models={'visual_probe':ridge(np.concatenate(xs),np.concatenate(ys)),'physical_id':ridge(ids,bits),
            'memory_ridge':ridge(mem,dy),'state_ridge':ridge(st,dy),'action_ridge':ridge(act,dy)}
    np.savez_compressed(a.out/'calibration_models.npz',**{f'{name}_{key}':val for name,model in models.items() for key,val in zip(['mean','scale','coef','target_mean'],model)})
    rows=[];raw=[]
    for seed in P['test_seeds']:
      if not (a.native/f'{seed}.npz').exists():continue
      d=read(a.data,seed);n=read(a.native,seed)
      assert str(n['data_sha256'])==digest(a.data/f'{seed}.npz')
      pv,av=n['predicted_visual'],n['actual_visual'];pp,ap=n['predicted_proprio'],n['actual_proprio']
      assert pv.shape[:3]==(9,6,6) and av.shape[:3]==(4,6,6)
      assert np.isfinite(pv).all() and np.isfinite(av).all()
      assert (n['adaptation_delta_sq'][1:]>0).all()
      # All candidates truly start at identical state and image. Check factor values equal on nonintervened axis.
      r=d['regime'];assert r[0,0]==r[1,0] and r[2,0]==r[3,0] and r[0,1]==r[2,1] and r[1,1]==r[3,1]
      assert r[2,0]>r[0,0] and r[0,1]>r[1,1]
      np.testing.assert_array_equal(d['query_visual'][:,:,0],np.broadcast_to(d['query_visual'][0,0,0],d['query_visual'][:,:,0].shape))
      # Primary: endpoint visual loss. Same target representation and all possible crossed histories.
      L=np.mean((pv[:,None,:,-1]-av[None,:,:,-1])**2,axis=(2,3))
      LP=np.mean((pp[:,None,:,-1]-ap[None,:,:,-1])**2,axis=(2,3))
      c=contrast(L);c.update({k+'_minus_correct':v-c['correct'] for k,v in c.items() if k!='correct'})
      row={'seed':seed,'shape':str(d['shape']),**{'visual_'+k:v for k,v in c.items()}}
      row.update({'proprio_'+k:v for k,v in contrast(LP).items()})
      truth=d['query_state'][:,:,-1,2:4]
      actual_xy=pred(models['visual_probe'],av[:,:,-1]);forecast_xy=pred(models['visual_probe'],pv[:,:,-1])
      phys=np.mean((forecast_xy[:,None]-truth[None])**2,axis=(2,3))
      row.update({'probe_'+k:v for k,v in contrast(phys).items()});row['probe_actual_mse']=mse(actual_xy,truth)
      for name,edges in [('friction',[(0,2),(1,3)]),('damping',[(0,1),(2,3)])]:
        true=np.stack([av[b,:,-1]-av[a,:,-1] for a,b in edges]);hat=np.stack([pv[b+1,:,-1]-pv[a+1,:,-1] for a,b in edges])
        xyz=np.stack([truth[b]-truth[a] for a,b in edges]);hxyz=np.stack([forecast_xy[b+1]-forecast_xy[a+1] for a,b in edges])
        row[f'{name}_true_latent_energy']=mse(true,0);row[f'{name}_predicted_latent_energy']=mse(hat,0)
        row[f'{name}_latent_contrast_mse']=mse(hat,true);row[f'{name}_latent_contrast_gain']=mse(true,0)-mse(hat,true)
        row[f'{name}_true_physical_energy']=mse(xyz,0);row[f'{name}_physical_contrast_gain']=mse(xyz,0)-mse(hxyz,xyz)
        row[f'{name}_support_block_rms']=float(np.sqrt(np.mean(np.stack([(d['support_state'][b,:,2:4]-d['support_state'][a,:,2:4])**2 for a,b in edges]))))
      ybits=np.array([[r//2,r%2] for r in range(4)]);yhat=pred(models['physical_id'],[features(d,r,0)[0] for r in range(4)])
      correct=(yhat>=.5)==ybits;row.update(id_friction=float(correct[:,0].mean()),id_damping=float(correct[:,1].mean()),id_joint=float(correct.all(1).mean()))
      # Within-context paired ordering is more useful than absolute classification across varied levels.
      row['id_friction_order']=float(np.mean([yhat[b,0]>yhat[a,0] for a,b in [(0,2),(1,3)]]))
      row['id_damping_order']=float(np.mean([yhat[b,1]>yhat[a,1] for a,b in [(0,1),(2,3)]]))
      loss_mem=np.zeros((4,4));loss_state=[];loss_action=[];loss_zero=[]
      for r in range(4):
        y=truth[r]-d['query_state'][r,:,0,2:4]
        for k in range(4):
          ms=[features(d,k,c)[3] for c in range(6)]
          loss_mem[k,r]=mse(pred(models['memory_ridge'],ms),y)
        loss_state.append(mse(pred(models['state_ridge'],[features(d,r,c)[1] for c in range(6)]),y))
        loss_action.append(mse(pred(models['action_ridge'],[features(d,r,c)[2] for c in range(6)]),y));loss_zero.append(mse(0,y))
      row.update(memory_correct=float(np.trace(loss_mem)/4),memory_crossed=float((loss_mem.sum()-np.trace(loss_mem))/12),
        state_only=float(np.mean(loss_state)),action_only=float(np.mean(loss_action)),zero_motion=float(np.mean(loss_zero)))
      row['memory_crossed_minus_correct']=row['memory_crossed']-row['memory_correct']
      row['state_minus_memory']=row['state_only']-row['memory_correct']
      # Each actual candidate endpoint serves as a fixed query goal; no goal used to adapt.
      regret=np.zeros((9,4));random_regret=[]
      for r in range(4):
        err=np.linalg.norm(truth[r,None,:,:]-truth[r,:,None,:],axis=-1) # [goal, candidate]
        random_regret.append(err.mean())
        for i in range(9):
          scores=np.mean((pv[i,None,:,-1]-av[r,:,None,-1])**2,axis=-1)
          choice=scores.argmin(1);regret[i,r]=err[np.arange(6),choice].mean()
      row.update({'regret_'+k:v for k,v in contrast(regret).items()});row['regret_random']=float(np.mean(random_regret))
      row['query_contact_fraction']=float((d['query_contacts'].sum(-1)>0).mean());row['support_contact_fraction']=float((d['support_contacts'].sum(-1)>0).mean())
      rows.append(row);raw.append(dict(seed=seed,visual_loss=L.tolist(),proprio_loss=LP.tolist(),probe_loss=phys.tolist(),memory_loss=loss_mem.tolist(),goal_regret=regret.tolist(),id_scores=yhat.tolist(),adaptation_losses=n['adaptation_losses'].tolist(),adaptation_delta_sq=n['adaptation_delta_sq'].tolist()))
    assert rows, 'no completed test contexts'
    ss={k:summary([r[k] for r in rows]) for k in rows[0] if k not in ['seed','shape']}
    data=dict(protocol_sha256=digest(HERE/'protocol.json'),coverage={'calibration':len(P['calibration_seeds']),'test_expected':len(P['test_seeds']),'test_completed':len(rows),'test_missing':sorted(set(P['test_seeds'])-{r['seed'] for r in rows}),'test_prediction_cells':len(rows)*9*4*6},summary=ss,raw_matrix=raw)
    (a.out/'analysis.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with (a.out/'metrics.csv').open('w') as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in ['visual_correct','visual_crossed','visual_crossed_minus_correct','visual_friction_cross_minus_correct','visual_damping_cross_minus_correct','visual_action_permuted_minus_correct','visual_frozen_minus_correct','friction_latent_contrast_gain','damping_latent_contrast_gain','id_friction','id_damping','id_joint','probe_actual_mse','probe_correct','memory_correct','memory_crossed','memory_crossed_minus_correct','state_only','action_only','regret_correct','regret_frozen']:
        print(k,ss[k]['mean'],ss[k]['ci95'])
    print('COVERAGE',data['coverage'])
if __name__=='__main__':main()
