from branches import render_features,set_regime,make_env
from native_budget import ROOT,gain_source
import json,numpy as np,joblib
P=json.loads((ROOT/'deploy_protocol.json').read_text());A=json.loads((ROOT/'branch_analysis.json').read_text());tree=joblib.load(ROOT/'paired_benefit_tree.joblib');g0,_,_=gain_source()
check_count=0;steps=0;maxerr=0
def check(x):
 global check_count
 assert x;check_count+=1
def boot(d):
 d=np.asarray(d,dtype=float);r=np.random.default_rng(8331);return [float(d.mean()),*np.quantile(r.choice(d,(20000,len(d)),replace=True).mean(1),[.025,.975]).tolist()]
groups={}
for c in P['conditions']:
 for mode in P['methods']:
  results=[]
  for seed in P['test_seeds']:
   d=np.load(ROOT/'deploy'/f'{seed}_{c}_{mode}.npz');z=d['trace'];check(z.shape==(200,14));e,ob,info,k=make_env(seed);check(np.array_equal(d['initial'],np.r_[info['pos_agent'],info['block_pose']]))
   errs=[];acts=[];chosen=0
   for t,a in enumerate(z):
    set_regime(e,t,c,k);query=t in [0,100];score=np.nan
    if t in [16,35,55,80]:
     i=[16,35,55,80].index(t);x=np.r_[ob['agent_pos'],errs[-4:],np.asarray(acts[-4:]).flatten(),render_features(ob)]
     if mode=='fixed':sel=i in [1,3]
     elif mode=='tracking':score=float(x[2:6].mean());sel=score>=A['thresholds']['tracking']
     else:score=float(tree.predict(x.reshape(1,-1))[0]);sel=score>=A['thresholds']['benefit_tree']
     if chosen<2 and (sel or 4-i==2-chosen):query=True;chosen+=1
    check(a[11]==int(query));check((np.isnan(score) and np.isnan(a[13])) or abs(score-a[13])<1e-9)
    x=ob['agent_pos'].copy();ob,r,_,_,info=e.step(a[:2]);res=float(np.linalg.norm(ob['agent_pos']-x-g0*(a[:2]-x)));errs.append(res);acts.append(a[:2])
    pred=np.r_[info['pos_agent'],info['block_pose'],r,info['coverage'],int(info['is_success']),info['n_contacts'],int(query),res]
    err=float(np.max(np.abs(pred-a[2:13])));check(err<1e-8);maxerr=max(maxerr,err);steps+=1
   check(chosen==2 and z[:,11].sum()==4);e.close()
   h=z[:,9]>0;results.append([z[-1,8],z[:,8].max(),float(h.any()),float(h[-1]),float(np.convolve(h.astype(int),np.ones(5),'valid').max()>=5),z[:,12].mean()])
  groups[c+':'+mode]=np.array(results)
comp={}
for c in P['conditions']:
 comp[c]={m:[boot(groups[c+':'+m][:,i]-groups[c+':fixed'][:,i]) for i in range(6)] for m in ['tracking','benefit_tree']}
out={'assertions':check_count,'steps':steps,'max_replay_error':maxerr,'columns':['final_coverage','max_coverage','ever','final','sustained5','tracking'],'groups':{k:{'mean':v.mean(0).tolist(),'individual':v.tolist()} for k,v in groups.items()},'paired':comp}
(ROOT/'deploy_verify.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v.mean(0).tolist() for k,v in groups.items()},indent=2));print('primary',comp['switch']['benefit_tree'][0])
