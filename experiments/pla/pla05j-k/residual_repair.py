import argparse,json,pathlib,hashlib
import numpy as np
from scipy.linalg import solve
import context_model as cm
R=pathlib.Path(__file__).resolve().parent
TASK='motion_damping';cm.TASK=TASK
out=R/'results'/TASK
def vectors(d,f):
 q,h,y,c,t=cm.feature(d);q=cm.standard(q,f['muq'],f['sdq']);h=cm.standard(h,f['muh'],f['sdh']);return np.column_stack([q,h]),y,c
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['fit','eval']);arg=p.parse_args()
 f=np.load(out/'weights.npz')
 if arg.stage=='fit':
    tr=cm.read(TASK,'fit');dev=cm.read(TASK,'development');x,y,c=vectors(tr,f);xd,yd,cd=vectors(dev,f)
    width=float(f['history_kernel_w']);reg=float(f['history_kernel_reg'])
    K=cm.kernel(x,x,width);oof=np.zeros_like(y);i=np.arange(len(y))//2
    # Hold out alternating complete pairs, no between-pair leakage.
    for v in [0,1]:
     train=i%2!=v;test=~train
     co=solve(K[np.ix_(train,train)]+reg*np.eye(train.sum()),y[train],assume_a='pos');oof[test]=K[np.ix_(test,train)]@co
    r=y-oof;r=(r.reshape(-1,2,y.shape[1])-r.reshape(-1,2,y.shape[1]).mean(1)[:,None]).reshape(r.shape)
    baseline=cm.predict(dev,f)['history_kernel'];base=cm.metric(dev,baseline)
    best=(base['nre']+base['endpoint_ratio'],0.,1.,.1,np.zeros_like(y),base);grid=[]
    for w in [.3,1.,3.]:
     k=cm.kernel(x,x,w);kd=cm.kernel(xd,x,w)
     for a in [.001,.01,.1]:
      co=solve(k+a*np.eye(len(x)),r,assume_a='pos');corr=(kd@co).reshape(cd.shape)
      for g in [.25,.5,1.]:
       mm=cm.metric(dev,baseline+g*corr);score=mm['nre']+mm['endpoint_ratio'];grid.append(dict(mm,width=w,reg=a,gain=g))
       if mm['accuracy']>=base['accuracy']-.02 and score<best[0]:best=(score,g,w,a,co,mm)
    s,g,w,a,co,mm=best;np.savez_compressed(out/'residual_weights.npz',coef=co,gain=g,width=w,regularization=a,train=x)
    (out/'residual_freeze.sha256').write_text(hashlib.sha256((out/'residual_weights.npz').read_bytes()).hexdigest())
    (out/'residual_development.json').write_text(json.dumps({'baseline':base,'selected':dict(mm,gain=g,width=w,regularization=a),'grid':grid},indent=2));print('dev',base,mm,g,w,a,flush=True)
 else:
    assert hashlib.sha256((out/'residual_weights.npz').read_bytes()).hexdigest()==(out/'residual_freeze.sha256').read_text()
    z=np.load(out/'residual_weights.npz');src=json.loads((R/'results/residual_source_fragment.json').read_text());cm.src=[dict(t,partition='confirmation') for t in src];d=cm.read(TASK,'confirmation');n=len(d[0]);rec=np.load(out/'fit_receipt.npz')
    already=[np.load(out/(s+'_predictions.npz')) for s in ['confirmation','test','fresh']]
    ids=set(rec['ids'])|set(rec['dev_ids']);hashes=set(rec['hashes'])|set(rec['dev_hashes'])
    for t in already:ids|=set(t['ids']);hashes|=set(t['hashes'])
    keep=np.array([a not in ids and h not in hashes for a,h in zip(d[0],d[3])]);d=tuple(a[keep] for a in d);assert len(d[0])>0
    x,y,c=vectors(d,f);pred=cm.predict(d,f);corr=(cm.kernel(x,z['train'],float(z['width']))@z['coef']).reshape(c.shape);pred['contrast_residual']=pred['history_kernel']+float(z['gain'])*corr
    _,_,_,cur,tar=cm.feature(d);np.savez_compressed(out/'residual_confirmation.npz',ids=d[0],hashes=d[3],current=cur,target=tar,**pred)
    rep={'raw_pairs':n,'excluded_overlap':n-len(d[0]),'metrics':{k:cm.metric(d,v) for k,v in pred.items()}};(out/'residual_confirmation.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if __name__=='__main__':main()
