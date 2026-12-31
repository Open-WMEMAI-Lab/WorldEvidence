"""Independent integrity audit of complete physical and prediction evidence."""
import csv,json,itertools,math
import numpy as np
import mujoco
from data_ops import H,P,load,digest,GOALS,target
from physics import XML,sim,actions
from scipy.stats import ttest_1samp
def main():
 count=0
 def check(x):
  nonlocal count
  assert bool(x),f'check {count+1}';count+=1
 for f in ['protocol_frozen.sha256','physics_frozen.sha256','learners_frozen.sha256','evaluation_frozen.sha256','selection.json.sha256','training_receipt.json.sha256']:
  for l in (H/f).read_text().splitlines():
   h,p=l.split(maxsplit=1);check(digest(H/p)==h)
 selection=json.loads((H/'selection.json').read_text());train=json.loads((H/'training_receipt.json').read_text())
 for split,hashes in [('train',train['train_data_sha256']),('development',selection['dev_data_sha256'])]:
  for seed,h in hashes.items():check(digest(H/'data'/split/f'{seed}.npz')==h)
 for file,h in train['model_sha256'].items():check(digest(H/'models'/file)==h)
 allseeds=set();counts={};data={}
 for split in ['train','development','test']:
  ds=load(split);data[split]=ds;counts[split]={'contexts':len(ds),'trajectories':0,'integration_steps':0}
  check(len(list((H/'data'/split).glob('*.npz')))==len(ds))
  for d in ds:
   seed=int(d['seed']);check(seed not in allseeds);allseeds.add(seed)
   n=len(d['codes']);check(np.array_equal(d['codes'],[0,1,2,5,6,7] if split!='test' else np.arange(8)))
   r=d['receipts'];f=d['factors'];geom=d['geometry'];check(np.allclose(r[:,:2],f[:,:2]));check(np.allclose(r[:,2:8],f[:,2,None]));check(np.allclose(r[:,11:],geom[None]))
   expected=f[:,0,None]/3*np.array([geom[1]**2+geom[2]**2,geom[0]**2+geom[2]**2,geom[0]**2+geom[1]**2])
   check(np.allclose(r[:,8:11],expected,rtol=1e-10))
   for col,bit,key in [(0,4,'mass'),(1,2,'friction'),(2,1,'damping')]:
    for lev in [0,1]:
     v=f[((d['codes']&bit)!=0)==bool(lev),col];lo,hi=P['factor_ranges'][key][lev];check(np.all((v>=lo)&(v<=hi)) and np.ptp(v)==0)
   ood=split=='test' and (seed-P['seeds'][split][0])%2==1
   check(bool(d['geometry_ood'])==ood);check((.073<=geom[0]<=.083 and .033<=geom[1]<=.041) if ood else (.055<=geom[0]<=.065 and .045<=geom[1]<=.055))
   for pref,cmd in zip(['support','query'],actions(split)):
    q=d[pref+'_qpos'];v=d[pref+'_qvel'];c=d[pref+'_contact'];w=d[pref+'_abs_work_j']
    check(np.array_equal(d[pref+'_action'],cmd));check(q.shape==(n,len(cmd),161,9));check(v.shape==(n,len(cmd),161,8));check(c.shape==w.shape==(n,len(cmd),160))
    check(np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(w).all());check((w>=0).all() and (c>=0).all())
    check(np.array_equal(q[:,:,0],np.broadcast_to(q[0,0,0],q[:,:,0].shape)))
    counts[split]['trajectories']+=n*len(cmd);counts[split]['integration_steps']+=n*len(cmd)*160
   a=d['support_action'];check(all(sorted(map(tuple,x))==sorted(map(tuple,a[0])) for x in a))
   for x in a:
    check(np.isclose(np.abs(x).sum(),np.abs(a[0]).sum()) and np.isclose((x*x).sum(),(a[0]*a[0]).sum()))
 check(not set(map(tuple,actions('train')[1].reshape(6,8))) & set(map(tuple,actions('test')[1].reshape(6,8))))
 # Independently reproduce selection directly from development arrays using explicit loops.
 def independent_quality(ds,heldout=False):
  amb=np.zeros(8);w=np.zeros(8);den=0
  for d in ds:
   s=target(d,'support');q=target(d,'query')[:,:,-4:-2].astype(float);n=len(q)
   L=np.linalg.norm(q[:,:,None,:]-GOALS[None,None,:,:],axis=-1);R=L-L.min(axis=1)[:,None,:]
   pairs=[(3,4)] if heldout else itertools.combinations(range(n),2)
   for i,j in pairs:
    B=np.mean([min(max(R[i,a,g],R[j,a,g]) for a in range(q.shape[1])) for g in range(len(GOALS))])
    for a in range(8):
     if np.max(np.abs(s[i,a]-s[j,a]))<=.010+1e-12:amb[a]+=1;w[a]+=B
    den+=1
  return amb/den,w/den*1000
 amb,w=independent_quality(data['development']);check(np.allclose(amb,selection['dev_ambiguity_fraction']));check(np.allclose(w,selection['dev_weighted_residual_mm']))
 pairs=[(i,j) for i,j in itertools.permutations(range(8),2) if w[i]<w[j]-1e-9 and abs(amb[i]-amb[j])<=.05+1e-12];a,b=min(pairs,key=lambda ij:(-(w[ij[1]]-w[ij[0]]),abs(amb[ij[0]]-amb[ij[1]]),*ij));check((a,b,int(np.argmin(amb)))==(selection['selected_A'],selection['selected_B'],selection['generic_G']))
 result=json.loads((H/'evaluation.json').read_text())
 for k,hold in [('all_pairs',False),('heldout_pair',True)]:
  amb,w=independent_quality(data['test'],hold);check(np.allclose(amb,result['qualification'][k]['ambiguity_fraction']));check(np.allclose(w,result['qualification'][k]['weighted_residual_mm']))
 # Independent raw trajectory replay on two untouched contexts, two regimes, each support/query.
 rep=0
 for d in [data['test'][0],data['test'][-1]]:
  hx,hy,hz=d['geometry']
  for r in [3,4]:
   mass,fric,damp=d['factors'][r];m=mujoco.MjModel.from_xml_string(XML.format(hx=hx,hy=hy,mass=mass,fric=fric));j=m.joint('free').id;adr=m.jnt_dofadr[j];m.dof_damping[adr:adr+6]=damp
   for pref,ix in [('support',a),('query',2)]:
    arrays=sim(m,d[pref+'_init'],d[pref+'_action'][ix])
    for k,z in zip(['qpos','qvel','contact','abs_work_j'],arrays):check(np.array_equal(z,d[pref+'_'+k][r,ix]))
    rep+=1
 # Independent explicit goal choice and regret from prediction endpoints; verify every row.
 truth={int(d['seed']): target(d,'query')[:,:,-4:-2].astype(float) for d in data['test']}
 rows=list(csv.DictReader((H/'evaluation.csv').open()));check(len(rows)==result['evaluation_rows'])
 with np.load(H/'predictions.npz',allow_pickle=False) as preds:
  check(len(preds.files)==result['prediction_arrays']);seen=set();reg={}
  for row in rows:
   seed=int(row['seed']);code=int(row['code']);key=row['model_seed']+'__'+row['arm'];k=(seed-P['seeds']['test'][0])*8+code
   check((seed,code,key) not in seen);seen.add((seed,code,key));pr=preds[key][k,:,-4:-2];act=truth[seed][code]
   cs=[];rs=[]
   for goal in GOALS:
    choice=min(range(6),key=lambda j:float(np.linalg.norm(pr[j]-goal)));ls=[math.dist(v,goal) for v in act]
    cs.append(choice);rs.append((ls[choice]-min(ls))*1000)
   check(cs==list(map(int,row['choices'].split(';'))));check(np.allclose(rs,list(map(float,row['regrets_mm'].split(';'))),atol=1e-8));check(np.isclose(np.mean(rs),float(row['mean_regret_mm']),atol=1e-8))
   reg[seed,code,row['model_seed'],row['arm']]=np.mean(rs)
  v=np.array([np.mean([reg[s,c,str(m),'B']-reg[s,c,str(m),'A'] for c in [3,4] for m in P['seeds']['model']]) for s in sorted(truth)])
  pr=result['families']['mlp']['contrasts']['primary_B_minus_A'];check(np.allclose(v,pr['values'],atol=1e-8));check(np.isclose(v.mean(),pr['mean_mm']));check(np.isclose(ttest_1samp(v,0).pvalue,pr['p']))
 out={'checks_passed':count,'replayed_trajectories':rep,'splits':counts,'no_gpu':True,'test_hashes':{str(s):digest(H/'data/test'/f'{s}.npz') for s in sorted(truth)}}
 (H/'verification.json').write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='test_hashes'})
if __name__=='__main__':main()
