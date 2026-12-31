import pathlib,json,numpy as np,hashlib
from scipy.linalg import solve
import context_model as cm
R=pathlib.Path(__file__).resolve().parent;od=R/'results/ood';src=cm.src.copy();fresh=[dict(x,partition='confirmation') for x in json.loads((R/'results/fresh_source_fragments.json').read_text())]
def pred(d,f,name):
 q,h,y,c,t=cm.feature(d);q=cm.standard(q,f['muq'],f['sdq']);h=cm.standard(h,f['muh'],f['sdh']);full=np.column_stack([q,h]);w=float(f[name+'_w']);K=cm.kernel(full,f['full'],w)
 v=K@f[name+'__coef'] if name=='history_kernel' else cm.kernel(q,f['qc'],w)@f[name+'__center']+K@f[name+'__response']
 return c+v.reshape(c.shape)
report={}
for task in cm.TASKS:
 p=od/task;freeze=json.loads((p/'freeze.json').read_text());name=freeze['selected'];assert hashlib.sha256((p/'weights.npz').read_bytes()).hexdigest()==freeze['weights_sha256'];f=np.load(p/'weights.npz')
 cm.src=fresh;test=cm.read(task,'confirmation');cm.src=src;sup=cm.read(task,'confirmation');keep=np.array([a not in set(test[0]) and h not in set(test[3]) for a,h in zip(sup[0],sup[3])]);sup=tuple(x[keep][:32] for x in sup);assert len(sup[0])==32
 q,h,y,c,t=cm.feature(sup);qt,ht,yt,ct,tt=cm.feature(test)
 mx=q.mean(0);sx=np.maximum(q.std(0),1e-3);mh=h.mean(0);sh=np.maximum(h.std(0),1e-3)
 x=np.column_stack([cm.standard(q,mx,sx),cm.standard(h,mh,sh)]);xt=np.column_stack([cm.standard(qt,mx,sx),cm.standard(ht,mh,sh)])
 ps=pred(sup,f,name);pt=pred(test,f,name);res=(t-ps).reshape(y.shape)
 K=cm.kernel(x,x,1.);KV=cm.kernel(xt,x,1.);support=KV@solve(K+.01*np.eye(len(K)),y,assume_a='pos');repair=KV@solve(K+.01*np.eye(len(K)),res,assume_a='pos')
 preds={'zero_shot':pt,'support_only':ct+support.reshape(ct.shape),'source_plus_residual':pt+repair.reshape(ct.shape)}
 report[task]={'support_pairs':len(sup[0]),'test_pairs':len(test[0]),'metrics':{k:cm.metric(test,v) for k,v in preds.items()}}
 np.savez_compressed(p/'support_predictions.npz',ids=test[0],hashes=test[3],support_ids=sup[0],support_hashes=sup[3],current=ct,target=tt,**preds);print(task,report[task],flush=True)
(od/'support_summary.json').write_text(json.dumps(report,indent=2))
