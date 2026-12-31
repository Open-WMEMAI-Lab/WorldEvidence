"""Frozen evaluation, independent context is the statistical unit."""
import json,csv,time
from pathlib import Path
import numpy as np,torch
from scipy.stats import t,ttest_1samp
from sklearn.preprocessing import PolynomialFeatures
from data_ops import H,P,load,target,feature,quality,metrics,digest,losses
from learners import Predictor,adapt_head,predict_ridge
from train import tensor

def paired(x):
 x=np.asarray(x,dtype=float); n=len(x); m=x.mean(); se=x.std(ddof=1)/np.sqrt(n)
 ci=[m-t.ppf(.975,n-1)*se,m+t.ppf(.975,n-1)*se]
 p=float(ttest_1samp(x,0).pvalue) if se else (1. if not m else 0.)
 rng=np.random.default_rng(P['seeds']['bootstrap']); b=x[rng.integers(0,n,(10000,n))].mean(1)
 return dict(n=n,mean_mm=float(m),t_ci95_mm=list(map(float,ci)),bootstrap_ci95_mm=np.quantile(b,[.025,.975]).tolist(),p=p,values=x.tolist())

def main():
 start=time.perf_counter();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 for f in ['selection.json','training_receipt.json']:
  assert digest(H/f)==(H/(f+'.sha256')).read_text().split()[0]
 sel=json.loads((H/'selection.json').read_text());a,b,g=[sel[k] for k in ['selected_A','selected_B','generic_G']]
 receipt=json.loads((H/'training_receipt.json').read_text())
 for k,v in receipt['model_sha256'].items():assert digest(H/'models'/k)==v
 dev=load('development'); ds=load('test'); N=len(ds)*8
 sx=np.repeat(np.stack([feature(d,'support') for d in ds]),8,axis=0)
 qx=np.repeat(np.stack([feature(d,'query') for d in ds]),8,axis=0)
 sy=np.concatenate([target(d,'support') for d in ds]); yq=np.concatenate([target(d,'query') for d in ds])
 stale=np.concatenate([target(d,'support')[np.arange(8)^2] for d in ds])
 norm=dict(np.load(H/'models/normalization.npz')); sx=(sx-norm['xm'])/norm['xs'];qx=(qx-norm['xm'])/norm['xs']
 sy=(sy-norm['ym'])/norm['ys'];stale=(stale-norm['ym'])/norm['ys']
 obj=np.tile([1,1,0,0],8);push=1-obj
 spec={
 'frozen':(None,None,None),'A':([a],sy[:,[a]],None),'B':([b],sy[:,[b]],None),
 'generic':([g],sy[:,[g]],None),'wrong_association':([b],sy[:,[a]],None),'stale':([a],stale[:,[a]],None),
 'carry_old_then_current':([a,a],np.stack([stale[:,a],sy[:,a]],1),None),
 'repeat_current':([a,a],sy[:,[a,a]],None),
 'reset_current_object_only':([a],sy[:,[a]],obj),'reset_current_pusher_only':([a],sy[:,[a]],push)}
 assert list(spec)==P['arms']
 allpred={};vals={};rows=[];calls=0;steps=0
 for seed in P['seeds']['model']+['ridge']:
  isridge=seed=='ridge';family='ridge' if isridge else 'mlp'
  if isridge:
   r=dict(np.load(H/'models/ridge.npz'));poly=PolynomialFeatures(degree=2).fit(np.zeros((1,14)));np.testing.assert_array_equal(poly.powers_,r['powers'])
  else:
   m=Predictor();m.load_state_dict(torch.load(H/'models'/f'mlp_{seed}.pt',map_location='cpu',weights_only=True));m.eval()
   with torch.no_grad():hq=m.encoder(tensor(qx));hs=m.encoder(tensor(sx))
  vals[str(seed)]={}
  for arm,(ix,y,mask) in spec.items():
   parts=[]
   for j in range(0,N,64):
    sl=slice(j,j+64)
    if isridge:p=predict_ridge(poly,r['W'],r['inv'],qx[sl],None if ix is None else sx[sl][:,ix],None if y is None else y[sl],mask)
    elif ix is None:
     with torch.no_grad():p=m.head(hq[sl]).numpy()
    else:
     p=adapt_head(m,hq[sl],hs[sl][:,ix],tensor(y[sl]),receipt['selected_lr'],mask).numpy()
     calls+=len(ix)*8;steps+=len(p)*len(ix)*8
    parts.append(p)
   pred=(np.concatenate(parts)*norm['ys']+norm['ym']).astype(np.float32)
   key=f'{seed}__{arm}';allpred[key]=pred
   mm=metrics(pred,yq);vals[str(seed)][arm]=mm['mean_regret_mm'].reshape(len(ds),8)
   for i,d in enumerate(ds):
    for code in range(8):
     k=i*8+code;row=dict(seed=int(d['seed']),model_seed=str(seed),family=family,code=code,heldout=code in (3,4),geometry_ood=bool(d['geometry_ood']),arm=arm)
     row.update({n:float(v[k]) for n,v in mm.items() if v.ndim==1});row['choices']=';'.join(map(str,mm['choices'][k]));row['regrets_mm']=';'.join(map(str,mm['regrets_mm'][k]));rows.append(row)
   print(seed,arm,'heldout regret mm',vals[str(seed)][arm][:,[3,4]].mean(),flush=True)
 np.savez_compressed(H/'predictions.npz',**allpred)
 with (H/'evaluation.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result=dict(contexts=len(ds),regime_contexts=N,query_profiles=6,goals=8,prediction_arrays=len(allpred),evaluation_rows=len(rows),adaptation_independent_gradient_steps=steps,adaptation_autograd_calls=calls,model_training_updates=receipt['training_updates'],seeds=P['seeds']['model'])
 contrasts={'primary_B_minus_A':('B','A'),'frozen_minus_A':('frozen','A'),'wrong_minus_A':('wrong_association','A'),'stale_minus_A':('stale','A'),'repeat_minus_carry':('repeat_current','carry_old_then_current'),'generic_minus_A':('generic','A')}
 result['families']={}
 for fam,ids in [('mlp',list(map(str,P['seeds']['model']))),('ridge',['ridge'])]:
  mats={arm:np.mean([vals[i][arm] for i in ids],axis=0) for arm in spec}
  sub=dict(contrasts={k:paired((mats[u]-mats[v])[:,[3,4]].mean(1)) for k,(u,v) in contrasts.items()},means={})
  for arm,v in mats.items():
   sub['means'][arm]=dict(heldout_mm=float(v[:,[3,4]].mean()),seen_mm=float(v[:,[0,1,2,5,6,7]].mean()),geometry_ID_heldout_mm=float(v[::2][:,[3,4]].mean()),geometry_OOD_heldout_mm=float(v[1::2][:,[3,4]].mean()))
  if fam=='mlp':
   ordered=sorted((v['p'],k) for k,v in sub['contrasts'].items() if not k.startswith('primary'));prev=0
   for j,(p,k) in enumerate(ordered):
    prev=max(prev,min(1,p*(len(ordered)-j)));sub['contrasts'][k]['holm_p']=prev
  result['families'][fam]=sub
 result['qualification']={}
 for name,indices in [('all_pairs',None),('heldout_pair',[3,4])]:
  q=[quality(d,indices) for d in ds];amb=np.stack([v[0] for v in q]);weighted=np.stack([v[1] for v in q])*1000
  gap=float((weighted[:,b]-weighted[:,a]).mean());ag=float((amb[:,b]-amb[:,a]).mean())
  result['qualification'][name]=dict(ambiguity_fraction=amb.mean(0).tolist(),weighted_residual_mm=weighted.mean(0).tolist(),B_minus_A_ambiguity=ag,B_minus_A_weighted_mm=gap,passed=abs(ag)<=.05 and gap>0,paired_weighted_difference=paired(weighted[:,b]-weighted[:,a]))
 result['physics']={}
 for ix in [a,b,g]:
  result['physics'][str(ix)]={'mean_abs_work_j':float(np.mean([d['support_abs_work_j'][:,ix].sum(-1).mean() for d in ds])),'contact_fraction':float(np.mean([np.mean(d['support_contact'][:,ix].sum(-1)>0) for d in ds]))}
 for bit,name in [(4,'mass'),(2,'friction'),(1,'damping')]:
  result['physics'][name+'_endpoint_difference_mm']=float(np.mean([np.linalg.norm(target(d,'query')[[c for c in range(8) if not c&bit],:,-4:-2]-target(d,'query')[[c|bit for c in range(8) if not c&bit],:,-4:-2],axis=-1).mean()*1000 for d in ds]))
 result['uniform_heldout_regret_mm']=float(metrics(yq,yq)['uniform_regret_mm'].reshape(len(ds),8)[:,[3,4]].mean())
 result['oracle_heldout_cost_mm']=float(metrics(yq,yq)['oracle_cost_mm'].reshape(len(ds),8)[:,[3,4]].mean())
 result['seconds']=time.perf_counter()-start
 (H/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print('completed',len(rows),'rows',flush=True)
if __name__=='__main__':main()
