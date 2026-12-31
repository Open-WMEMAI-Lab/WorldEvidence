"""Evaluate paired physical responses on Reacher and Cube. Inference uses image histories and actions with a fixed target encoder; simulator state, mode labels, pair IDs and future frames are excluded. Pair IDs define training groups and split checks."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse, json, hashlib, pathlib, sys, subprocess
from io import BytesIO
import numpy as np
from PIL import Image
import lance
from lance.file import LanceFileReader
from scipy.linalg import solve
from scipy.spatial.distance import cdist
R=pathlib.Path(__file__).resolve().parent
BASE=R/'previous/WorldEvidence_PLA05IJK/pla05i'
UP=BASE/'upstream'; sys.path.insert(0,str(UP))
from contextworld.benchmarks.paired_latent_response import paired_latent_response_metrics
MAN=[json.loads(x) for x in (UP/'contextworld/resources/manifest.jsonl').read_text().splitlines()]
REV='7333a70f44bbe96ed84ac8dfb565e65766cd2194'
TASKS={'robot_arm_mass':'reacher-arm-mass','cube_gripper_carry':'cube-gripper-carry'}
METHODS=['persistence','query_kernel','history_kernel','paired_kernel']
def digest_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()
def verified(p):
    k=str(p.relative_to(BASE/'data')); row=next(x for x in MAN if x['path']==k)
    assert p.stat().st_size==row['bytes'] and digest_file(p)==row['sha256'],k
    return row
def descriptor(im,task):
    # Physically motivated fixed chromatic masks, brightness-invariant up to quantization.
    # Low-dimensional moments + spatial chroma residual keep target separation visible.
    x=np.asarray(im,np.float64)/255.; c=x/(x.sum(2,keepdims=True)+1e-6)
    r,g,b=c.transpose(2,0,1); H,W=r.shape; yy,xx=np.mgrid[:H,:W]; xx=(xx+.5)/W; yy=(yy+.5)/H
    if task=='robot_arm_mass':
        w1=np.maximum(r-b-.07,0); w2=np.maximum(r-g-.065,0)
        # Restrict to orange/yellow arm; second mask emphasizes orange tip.
        w1*=r>g; w2*=g>b
    else:
        w1=np.maximum((r+b)*.5-g-.035,0)
        w2=np.maximum((r+b)*.5-g-.015,0)*(r>.28)
    vals=[]
    for w in [w1,w2]:
        s=w.sum()+1e-12; mx=(w*xx).sum()/s; my=(w*yy).sum()/s
        vals += [mx,my,s/(H*W), (w*(xx-mx)**2).sum()/s,(w*(yy-my)**2).sum()/s,(w*(xx-mx)*(yy-my)).sum()/s]
    # normalized intensity image feature, same robust target for all baselines;
    # reduced contribution of spatial pixels to avoid swamping object moments.
    chroma=np.concatenate([r-g,g-b],axis=1).reshape(14,H//14,28,W//14).mean((1,3))
    vals.extend((.15*chroma.ravel()).tolist())
    return np.asarray(vals)
def encode(im,task):
    # Fixed corruptions applied only to history frame 1, no future/query corruption.
    out=np.clip(np.round(im.astype(float)*.6),0,255).astype(np.uint8)
    return descriptor(im,task),descriptor(out,task)
def decode(tab,task,source):
    cube=task=='cube_gripper_carry'; sk='model_step_idx' if cube else 'step_idx'; ak='action_block' if cube else 'action'
    cols=['episode_idx',sk,'pixels',ak,'pair_id','hidden_mode']
    rows={k:tab[k].to_pylist() for k in cols}
    ix={}
    for i,e in enumerate(rows['episode_idx']): ix.setdefault(e,[]).append(i)
    pairs={}
    for rr in ix.values():
        rr=sorted(rr,key=lambda k:rows[sk][k]); expected=list(range(4 if cube else 20))
        if [rows[sk][k] for k in rr]!=expected: raise RuntimeError('incomplete episode')
        pid=rows['pair_id'][rr[0]]; mode=rows['hidden_mode'][rr[0]]
        assert all(rows['pair_id'][k]==pid and rows['hidden_mode'][k]==mode for k in rr)
        pick=[0,1,2,3] if cube else [0,5,10,15]
        ims=np.stack([np.asarray(Image.open(BytesIO(rows['pixels'][rr[i]])).convert('RGB')) for i in pick])
        z=np.stack([descriptor(x,task) for x in ims])
        dark=encode(ims[1],task)[1]
        ac=np.asarray([rows[ak][j] for j in rr]).reshape(4,5,-1)
        if mode in pairs.setdefault(pid,{}):raise RuntimeError('duplicate mode')
        pairs[pid][mode]=(ims,z,dark,ac)
    ids=[];zs=[];ds=[];acts=[];hashes=[];example=None
    for pid,p in sorted(pairs.items()):
        if len(p)!=2:raise RuntimeError('missing partner')
        a,b=[p[k] for k in sorted(p)]
        for k in [0,2]: assert np.array_equal(a[0][k],b[0][k]),(pid,'query or initial frame mismatch')
        assert np.array_equal(a[3],b[3])
        assert not np.array_equal(a[0][1],b[0][1])
        assert not np.array_equal(a[0][3],b[0][3])
        ids.append(pid);zs.append([a[1],b[1]]);ds.append([a[2],b[2]]);acts.append(a[3])
        hashes.append(hashlib.sha256(a[0][2].tobytes()).hexdigest())
        if example is None:example=np.stack([a[0],b[0]])
    print(task,source,len(ids),flush=True)
    return dict(ids=np.asarray(ids),z=np.asarray(zs),dark=np.asarray(ds),a=np.asarray(acts),hashes=np.asarray(hashes),example=example)
def load(task,split):
    root=BASE/'data/components'/TASKS[task]/split
    cols=['episode_idx','model_step_idx' if task=='cube_gripper_carry' else 'step_idx','pixels','action_block' if task=='cube_gripper_carry' else 'action','pair_id','hidden_mode']
    if split=='training':
        f=sorted((root/'data').glob('*.lance'))[0]; rec=[verified(f)]
        tab=LanceFileReader(str(f)).read_all().to_table().select(cols)
    else:
        rec=[verified(f) for f in sorted(root.rglob('*')) if f.is_file()]
        tab=lance.dataset(str(root)).to_table(columns=cols)
    data=decode(tab,task,split);data['source_manifest']=rec
    if split!='training':assert len(data['ids'])==256
    return data
def features(data,mode='clean',history='correct'):
    z=data['z'].copy()
    if mode=='dark_history':z[:,:,1]=data['dark']
    if history=='swapped':z[:,:,1]=z[:,::-1,1]
    if history=='no_evidence':z[:,:,1]=z[:,:,0]
    N=len(z); d=z.shape[-1]; a=data['a'][:,:3]
    # Use the first 15 past/current commands as context; reserve the final block for prediction.
    # Mean and end-start per block; action signs retained.
    acts=np.concatenate([a.mean(2),a[:,:, -1]-a[:,:,0]],-1).reshape(N,-1)
    q=np.concatenate([z[:,:,2].reshape(N*2,d),np.repeat(acts,2,axis=0)],1)
    h=np.concatenate([z[:,:,1]-z[:,:,0],z[:,:,2]-z[:,:,1]],-1).reshape(N*2,2*d)
    c=data['z'][:,:,2]; t=data['z'][:,:,3]
    return q,h,(t-c).reshape(N*2,d),c,t
def kernel(x,y,width):return np.exp(-cdist(x,y,'sqeuclidean')/(2*width*width*x.shape[1]))
def scale(a,mu,sd):return np.clip((a-mu)/sd,-12,12)
def metrics(ids,p,t,c,verify=False):
    e=((p-t)**2).sum(-1);wrong=((p-t[:,::-1])**2).sum(-1);cross=((p[:,::-1]-t)**2).sum(-1)
    d=t[:,1]-t[:,0];dp=p[:,1]-p[:,0]; sep=(np.any(d!=0,1));assert sep.all()
    nre=float(((dp-d)**2).sum()/(d*d).sum())
    # Compare published aggregate normalized-response computation on frozen arrays.
    if verify:
        official,_=paired_latent_response_metrics(pair_ids=ids.tolist(),predicted_first=p[:,0],predicted_second=p[:,1],target_first=t[:,0],target_second=t[:,1])
        # official scorer's aggregate NRE key (inspect at runtime).
        if 'normalized_response_error' in official:assert abs(float(official['normalized_response_error'])-nre)<1e-9
    else:official=None
    return dict(accuracy=float((e<wrong).mean()),history_win=float((e<cross).mean()),nre=nre,endpoint_ratio=float(e.sum()/((c-t)**2).sum()),pairs=len(ids),target_separated=int(sep.sum()),official=official)
def predict(f,data,method,mode='clean',history='correct'):
    q,h,_,c,t=features(data,mode,history)
    if method=='persistence':return c.copy()
    q=scale(q,f['muq'],f['sdq']);h=scale(h,f['muh'],f['sdh']);full=np.column_stack([q,h])
    w=float(f[method+'_w'])
    if method=='query_kernel':v=kernel(q,f['qc'],w)@f[method+'_coef']
    elif method=='history_kernel':v=kernel(full,f['full'],w)@f[method+'_coef']
    else:v=kernel(q,f['qc'],w)@f[method+'_center']+kernel(full,f['full'],w)@f[method+'_response']
    return c+v.reshape(c.shape)
def train(tr,dv):
    q,h,y,c,t=features(tr); qd,hd,_,cd,td=features(dv)
    muq=q.mean(0); sdq=np.maximum(q.std(0),.001); muh=h.mean(0); sdh=np.maximum(h.std(0),.001)
    q=scale(q,muq,sdq); h=scale(h,muh,sdh); qd=scale(qd,muq,sdq);hd=scale(hd,muh,sdh)
    full=np.column_stack([q,h]); val=np.column_stack([qd,hd]); qc=q[::2]
    yc=y.reshape(-1,2,y.shape[-1]).mean(1);res=(y.reshape(-1,2,y.shape[-1])-yc[:,None]).reshape(y.shape)
    f=dict(muq=muq,sdq=sdq,muh=muh,sdh=sdh,full=full,qc=qc); dev={}
    for name in METHODS[1:]:
        candidates=[]
        for width in [.3,1.,3.]:
            KQ=kernel(qc,qc,width);ZQ=kernel(qd,qc,width)
            KH=kernel(full,full,width);ZH=kernel(val,full,width)
            W_inv=np.eye(len(KH))*2/3
            a=np.arange(0,len(KH),2);W_inv[a,a+1]=W_inv[a+1,a]=1/3
            for reg in [.001,.01,.1]:
                if name=='query_kernel':C=solve(KQ+reg*np.eye(len(KQ)),yc,assume_a='pos');pred=ZQ@C;pars={'coef':C}
                elif name=='history_kernel':C=solve(KH+reg*np.eye(len(KH)),y,assume_a='pos');pred=ZH@C;pars={'coef':C}
                else:
                    C=solve(KQ+reg*np.eye(len(KQ)),yc,assume_a='pos')
                    P=solve(KH+reg*W_inv,res,assume_a='pos');pred=ZQ@C+ZH@P;pars={'center':C,'response':P}
                m=metrics(dv['ids'],cd+pred.reshape(cd.shape),td,cd)
                candidates.append((m['nre']+m['endpoint_ratio'],width,reg,m,pars))
        best=min(candidates,key=lambda x:x[0]);_,width,reg,m,pars=best
        f[name+'_w']=np.asarray(width);f[name+'_reg']=np.asarray(reg)
        f.update({name+'_'+k:v for k,v in pars.items()})
        dev[name]=dict(m,width=width,reg=reg)
    return f,dev
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['fit','test'],required=True);p.add_argument('--task',choices=TASKS,required=True);a=p.parse_args()
    out=R/'results'/a.task;out.mkdir(parents=True,exist_ok=True)
    if a.stage=='fit':
        tr=load(a.task,'training');dv=load(a.task,'development')
        assert not set(tr['hashes'])&set(dv['hashes'])
        f,dev=train(tr,dv);np.savez_compressed(out/'weights.npz',**f)
        (out/'freeze.sha256').write_text(digest_file(out/'weights.npz'))
        np.savez_compressed(out/'fit_receipt.npz',train_ids=tr['ids'],train_hashes=tr['hashes'],dev_ids=dv['ids'],dev_hashes=dv['hashes'])
        (out/'development.json').write_text(json.dumps(dict(train_pairs=len(tr['ids']),dev_pairs=len(dv['ids']),metrics=dev,source_manifest=tr['source_manifest']+dv['source_manifest']),indent=2))
        print(a.task,dev,flush=True)
    else:
        assert digest_file(out/'weights.npz')==(out/'freeze.sha256').read_text()
        f=np.load(out/'weights.npz');rec=np.load(out/'fit_receipt.npz');te=load(a.task,'test')
        q_overlap=set(te['hashes'])&(set(rec['train_hashes'])|set(rec['dev_hashes']))
        id_overlap=set(te['ids'])&(set(rec['train_ids'])|set(rec['dev_ids']))
        assert not q_overlap
        _,_,_,c,t=features(te);preds={};m={}
        for method in METHODS:
            for mode,history in [('clean','correct'),('dark_history','correct'),('clean','swapped'),('clean','no_evidence')]:
                pred=predict(f,te,method,mode,history);name=method+'__'+mode+'__'+history
                preds[name]=pred;m[name]=metrics(te['ids'],pred,t,c,verify=True)
        np.savez_compressed(out/'test_predictions.npz',ids=te['ids'],hashes=te['hashes'],current=c,target=t,**preds)
        np.savez_compressed(out/'example.npz',frames=te['example'],pair_id=te['ids'][0])
        ims=te['example'];H,W=ims.shape[2:4];Image.fromarray(ims.transpose(0,2,1,3,4).reshape(2*H,4*W,3)).save(out/'example.png')
        rep=dict(test_pairs=len(te['ids']),query_hash_overlap=len(q_overlap),id_overlap=len(id_overlap),source_manifest=te['source_manifest'],metrics=m)
        (out/'test.json').write_text(json.dumps(rep,indent=2));print(a.task,{k:{x:v[x] for x in ('accuracy','history_win','nre','endpoint_ratio')} for k,v in m.items()},flush=True)
if __name__=='__main__':main()
