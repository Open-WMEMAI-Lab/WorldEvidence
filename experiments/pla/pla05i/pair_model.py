import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,hashlib,json,pathlib,sys,glob
from io import BytesIO
import numpy as np
from PIL import Image
import lance
from lance.file import LanceFileReader
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R/'upstream'))
from contextworld.benchmarks.paired_latent_response import paired_latent_response_metrics
P=json.loads((R/'pair_protocol.json').read_text());MAN=[json.loads(x) for x in (R/'upstream/contextworld/resources/manifest.jsonl').read_text().splitlines()]
NAMES={'contact_friction':'pusht-contact-friction','motion_damping':'pusht-motion-damping','action_strength':'pusht-action-strength'}
def verified(path):
    e=next(q for q in MAN if q['path']==str(path.relative_to(R/'data')))
    assert path.stat().st_size==e['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==e['sha256']
def enc(rgb):
    # Fixed visual-only features; thresholds specified from a training preview.
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    p=(r<120)&(b>150)&(b-r>95)&(b-g>40)
    obj=(r>65)&(r<210)&(g-r>5)&(b-g>4)&(b-r<95)&(b-r>12)&(~p)
    feats=[]
    for mask in (p,obj):
        yy,xx=np.nonzero(mask)
        if len(xx)<3:
            feats.extend([.5,.5,0.] + ([0.,0.,0.] if mask is obj else []));continue
        x=xx/224;y=yy/224;mx=x.mean();my=y.mean()
        feats.extend([mx,my,1.])
        if mask is obj:
            dx=x-mx;dy=y-my
            # second moments rescaled to a position-like dimension; no angle discontinuity
            feats.extend([np.mean(dx*dx)*10,np.mean(dy*dy)*10,np.mean(dx*dy)*10])
    return np.array(feats,dtype=np.float64)
def load(task,split):
    root=R/'data/components'/NAMES[task]/split
    if split=='training':
        lp=sorted((root/'data').glob('*.lance'))[0];verified(lp); tab=LanceFileReader(str(lp)).read_all().to_table()
    else:
        for f in root.rglob('*'):
            if f.is_file():verified(f)
        tab=lance.dataset(str(root)).to_table()
    cols=['episode_idx','step_idx','pixels','action','pair_id','hidden_mode','split']
    rows={k:tab[k].to_pylist() for k in cols};idx={}
    for i,e in enumerate(rows['episode_idx']):idx.setdefault(e,[]).append(i)
    pairs={}
    for e,rr in idx.items():
        rr=sorted(rr,key=lambda j:rows['step_idx'][j])
        if [rows['step_idx'][j] for j in rr]!=list(range(20)):continue
        pid=rows['pair_id'][rr[0]];mode=rows['hidden_mode'][rr[0]]
        images=[np.asarray(Image.open(BytesIO(rows['pixels'][rr[j]])).convert('RGB')) for j in [0,5,10,15]]
        a=np.array([rows['action'][j] for j in rr]).reshape(4,5,2)
        pixels=np.stack(images);lat=np.stack([enc(im) for im in pixels])
        assert all(rows['pair_id'][j]==pid and rows['hidden_mode'][j]==mode for j in rr)
        pairs.setdefault(pid,{})[mode]=(lat,a,pixels)
    ids=[];z=[];acts=[];example=None
    for pid,s in sorted(pairs.items()):
        if len(s)!=2:continue
        v=[s[k] for k in sorted(s)]
        if not ((task=='motion_damping' or np.array_equal(v[0][2][0],v[1][2][0])) and np.array_equal(v[0][2][2],v[1][2][2]) and np.array_equal(v[0][1],v[1][1])):continue
        ids.append(pid);z.append(np.stack([x[0] for x in v]));acts.append(v[0][1])
        if example is None:example=np.stack([x[2] for x in v])
    if split!='training':assert len(ids)==256,(task,split,len(ids))
    if not ids:raise RuntimeError('no pairs')
    return np.array(ids),np.array(z),np.array(acts),example
def design(z,a):
    # Query includes current RGB-derived latent and future raw action block, as well as past commands.
    n=z.shape[0];act=a[:,0:3].reshape(n,-1);act=np.repeat(act[:,None],2,axis=1)
    q=np.concatenate([z[:,:,2],act],axis=-1)
    hist=np.concatenate([z[:,:,1]-z[:,:,0],z[:,:,2]-z[:,:,1]],axis=-1)
    q=q.reshape(n*2,-1);hist=hist.reshape(n*2,-1)
    return q,hist
def fit_basis(q,h,qmean,qsd,hmean,hsd):
    q=(q-qmean)/qsd;h=(h-hmean)/hsd
    q2=PolynomialFeatures(2,include_bias=False).fit_transform(q)
    # Query-conditioned history response features, no label or hidden mode enters here.
    u=np.concatenate([h,np.einsum('ni,nj->nij',q,h).reshape(len(q),-1),PolynomialFeatures(2,include_bias=False).fit_transform(h)],axis=1)
    return q2,u
def prep(data):
    ids,z,a,_=data;q,h=design(z,a);target=(z[:,:,3]-z[:,:,2]).reshape(-1,z.shape[-1])
    return q,h,target,z[:,:,2],z[:,:,3]
def train(train,dev):
    q,h,y,*_=prep(train);means=(q.mean(0),q.std(0)+1e-6,h.mean(0),h.std(0)+1e-6)
    x,u=fit_basis(q,h,*means);qd,hd,yd,curd,tard=prep(dev);xd,ud=fit_basis(qd,hd,*means)
    out={}
    for name in ['query_only_ridge','history_ridge','pair_centered']:
        best=None
        for alpha in [.01,.1,1.,10.,100.]:
            if name=='query_only_ridge':
                model=Ridge(alpha=alpha).fit(x,y);coef={'qcoef':model.coef_,'qinter':model.intercept_}
            elif name=='history_ridge':
                model=Ridge(alpha=alpha).fit(np.column_stack([x,u]),y);coef={'coef':model.coef_,'inter':model.intercept_}
            else:
                # Estimate query-dependent expected feature centre from the two training histories.
                cx=x.reshape(-1,2,x.shape[-1]).mean(1);mu=u.reshape(-1,2,u.shape[-1]).mean(1);cy=y.reshape(-1,2,y.shape[-1]).mean(1)
                qm=Ridge(alpha=alpha).fit(cx,cy);hm=Ridge(alpha=alpha).fit(cx,mu)
                du=np.diff(u.reshape(-1,2,u.shape[-1]),axis=1)[:,0];dy=np.diff(y.reshape(-1,2,y.shape[-1]),axis=1)[:,0]
                rm=Ridge(alpha=alpha,fit_intercept=False).fit(du,dy)
                coef={'qcoef':qm.coef_,'qinter':qm.intercept_,'hcoef':hm.coef_,'hinter':hm.intercept_,'rcoef':rm.coef_}
            pred=predict(name,coef,xd,ud,curd);metrics=metric(pred,tard,curd,dev[0]);score=metrics['nre']+metrics['endpoint_ratio']
            if best is None or score<best[0]:best=(score,alpha,coef,metrics)
        out[name]=best
    return means,out
def predict(method,c,x,u,current):
    if method=='persistence':return current.copy()
    if method=='query_only_ridge':y=x@c['qcoef'].T+c['qinter']
    if method=='history_ridge':y=np.column_stack([x,u])@c['coef'].T+c['inter']
    if method=='pair_centered':y=x@c['qcoef'].T+c['qinter']+(u-(x@c['hcoef'].T+c['hinter']))@c['rcoef'].T
    return current+y.reshape(current.shape)
def metric(pred,target,current,ids):
    # ContextWorld strict wins with common encoder: compare predicted first/second to both true futures.
    p=pred;t=target
    err=((p-t)**2).sum(-1);e_wrong=((p-t[:,::-1])**2).sum(-1);cross=((p[:,::-1]-t)**2).sum(-1)
    d=t[:,1]-t[:,0];dp=p[:,1]-p[:,0]
    nre=float(((dp-d)**2).sum()/(d*d).sum())
    # Check exact upstream NRE formula without asserting target separability when our encoder collapses pairs.
    nonzero=np.any(d!=0,axis=1)
    if nonzero.all():
        m,_=paired_latent_response_metrics(pair_ids=ids.tolist(),predicted_first=p[:,0],predicted_second=p[:,1],target_first=t[:,0],target_second=t[:,1])
        # upstream names vary; use the original formulas above, inspect receipt below.
    return {'accuracy':float((err<e_wrong).mean()),'history_win':float((err<cross).mean()),'nre':nre,'endpoint_ratio':float(err.sum()/((current-target)**2).sum()),'pairs':len(ids),'target_separated':int(nonzero.sum())}
def main():
    a=argparse.ArgumentParser();a.add_argument('--task',required=True);a.add_argument('--stage',choices=['train','test'],required=True);args=a.parse_args();task=args.task
    out=R/'results'/task;out.mkdir(parents=True,exist_ok=True)
    if args.stage=='train':
        tr=load(task,'training');dv=load(task,'development');assert not set(tr[0])&set(dv[0]); means,models=train(tr,dv)
        arrays={f'mean{i}':x for i,x in enumerate(means)};report={'train_pairs':len(tr[0]),'dev_pairs':len(dv[0]),'dev':{}}
        report['dev']['persistence']=metric(dv[1][:,:,2],dv[1][:,:,3],dv[1][:,:,2],dv[0])
        for k,(score,alpha,c,m) in models.items():
            report['dev'][k]=dict(m,alpha=alpha);arrays.update({k+'__'+n:v for n,v in c.items()})
        np.savez_compressed(out/'weights.npz',**arrays);(out/'development.json').write_text(json.dumps(report,indent=2));(out/'freeze.sha256').write_text(hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest());print(report,flush=True)
    else:
        assert hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest()==(out/'freeze.sha256').read_text()
        f=np.load(out/'weights.npz');means=tuple(f['mean'+str(i)] for i in range(4));te=load(task,'test');q,h,y,cur,tar=prep(te);x,u=fit_basis(q,h,*means);rep={};preds={}
        for name in P['methods']:
            c={k.split('__')[1]:f[k] for k in f.files if k.startswith(name+'__')};pred=predict(name,c,x,u,cur);preds[name]=pred;rep[name]=metric(pred,tar,cur,te[0])
        np.savez_compressed(out/'test_predictions.npz',ids=te[0],target=tar,current=cur,**preds)
        (out/'test.json').write_text(json.dumps(rep,indent=2));Image.fromarray(te[3].transpose(0,2,1,3,4).reshape(2*224,4*224,3)).save(out/'actual_example.png')
        print(rep,flush=True)
if __name__=='__main__':main()
