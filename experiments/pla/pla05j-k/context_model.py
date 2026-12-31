import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,hashlib,json,pathlib,sys
import numpy as np
from io import BytesIO
from PIL import Image
from scipy.linalg import solve
from scipy.spatial.distance import cdist
import lance
from lance.file import LanceFileReader
R=pathlib.Path(__file__).resolve().parent;U=R.parent/'pla05i'
sys.path.insert(0,str(U));import pair_model as old
P=json.loads((R/'context_protocol.json').read_text())
src=json.loads((R/'results/source_fragments.json').read_text())
TASKS=['contact_friction','action_strength','motion_damping']
def decode(table,task):
    rows={k:table[k].to_pylist() for k in ['episode_idx','step_idx','pixels','action','pair_id','hidden_mode']}
    ix={}
    for i,e in enumerate(rows['episode_idx']):ix.setdefault(e,[]).append(i)
    pairs={}
    for rr in ix.values():
        rr=sorted(rr,key=lambda k:rows['step_idx'][k])
        if [rows['step_idx'][k] for k in rr]!=list(range(20)):continue
        pid=rows['pair_id'][rr[0]];mode=rows['hidden_mode'][rr[0]]
        images=[np.asarray(Image.open(BytesIO(rows['pixels'][rr[j]])).convert('RGB')) for j in (0,5,10,15)]
        z=np.stack([old.enc(im) for im in images]);a=np.array([rows['action'][k] for k in rr]).reshape(4,5,2)
        # Raw frame equality is checked before extracting a compact training pair.
        h=[hashlib.sha256(x.tobytes()).hexdigest() for x in images]
        pairs.setdefault(pid,{})[mode]=(z,a,h)
    ids=[];z=[];act=[];hashes=[]
    for pid,v in sorted(pairs.items()):
        if len(v)!=2:continue
        l,r=[v[k] for k in sorted(v)]
        if l[2][2]!=r[2][2] or not np.array_equal(l[1],r[1]) or (task!='motion_damping' and l[2][0]!=r[2][0]):continue
        ids.append(pid);z.append([l[0],r[0]]);act.append(l[1]);hashes.append(l[2][2])
    return np.array(ids),np.array(z),np.array(act),np.array(hashes)
def read(task,split):
    cols=['episode_idx','step_idx','pixels','action','pair_id','hidden_mode']
    if split in ('fit','confirmation'):
        parts=[]
        for t in src:
            if t['task']==task and t['partition']==split:
                assert t['status']=='verified'
                p=U/'data'/t['path'];old.verified(p);parts.append(decode(LanceFileReader(str(p)).read_all().to_table().select(cols),task))
        ret=tuple(np.concatenate([x[i] for x in parts]) for i in range(4))
        assert len(set(ret[0]))==len(ret[0])
        return ret
    root=U/'data/components'/old.NAMES[task]/split
    for p in root.rglob('*'):
        if p.is_file():old.verified(p)
    ret=decode(lance.dataset(str(root)).to_table(columns=cols),task)
    assert len(ret[0])==256
    return ret
def feature(data):
    _,z,a,_=data
    # Common fixed latent and actions; physically meaningful differences included in both methods.
    n=len(z);cur=z[:,:,2];q,h=old.design(z,a)
    # Compress repeated raw commands into physical per-block means and end differences.
    aa=a[:,:3];summary=np.concatenate([aa.mean(2),aa[:,:, -1]-aa[:,:,0]],axis=-1).reshape(n,-1)
    q=np.concatenate([cur.reshape(n*2,-1),np.repeat(summary,2,axis=0)],axis=-1)
    # Model relative positions between pusher and object, plus relative motions in the observed history.
    rel=z[:,:,:3,:2]-z[:,:,:3,3:5]
    h=np.concatenate([h,np.diff(rel,axis=2).reshape(n*2,-1),rel[:,:,1].reshape(n*2,-1)],axis=-1)
    y=(z[:,:,3]-cur).reshape(n*2,-1)
    return q,h,y,cur,z[:,:,3]
def standard(x,mu,sd):return np.clip((x-mu)/sd,-12,12)
def kernel(x,y,w):return np.exp(-cdist(x,y,'sqeuclidean')/(2*w*w*x.shape[1]))
def metric(data,pred):
    _,_,_,c,t=feature(data);return old.metric(pred,t,c,data[0])
def fit(train,dev):
    q,h,y,_,_=feature(train);qd,hd,_,cd,_=feature(dev)
    muq=q.mean(0);sdq=np.maximum(q.std(0),1e-3);muh=h.mean(0);sdh=np.maximum(h.std(0),1e-3)
    q=standard(q,muq,sdq);h=standard(h,muh,sdh);qd=standard(qd,muq,sdq);hd=standard(hd,muh,sdh)
    full=np.column_stack([q,h]);val=np.column_stack([qd,hd]);qc=q[::2]
    ym=y.reshape(-1,2,y.shape[-1]).mean(1);res=(y.reshape(-1,2,y.shape[-1])-ym[:,None]).reshape(y.shape)
    # D has two nonzero entries per pair. Weighted residual + within-pair contrast penalty.
    # In transformed coordinates, centre and difference each get positive weights.
    models={};devlog={}
    for name in ['history_kernel','paired_kernel']:
      best=None;grid=[]
      for w in [.3,1.,3.]:
        K=kernel(full,full,w);KV=kernel(val,full,w)
        if name=='paired_kernel':
            KC=kernel(qc,qc,w);KCV=kernel(qd,qc,w)
            # Square loss ||K b-r||^2 + ||D(K b-r)||^2. In dual: (K+lambda W^-1)b=r with W=I+D^T D.
            # Inverse of each 2x2 W block [[2,-1],[-1,2]] is [[2,1],[1,2]]/3.
            wi=np.eye(len(K))*2/3
            a=np.arange(0,len(K),2);wi[a,a+1]=wi[a+1,a]=1/3
        for reg in [.001,.01,.1]:
            if name=='history_kernel':
                coef=solve(K+reg*np.eye(len(K)),y,assume_a='pos');p=cd+(KV@coef).reshape(cd.shape);pars={'coef':coef}
            else:
                center=solve(KC+reg*np.eye(len(KC)),ym,assume_a='pos');resp=solve(K+reg*wi,res,assume_a='pos');p=cd+(KCV@center+KV@resp).reshape(cd.shape);pars={'center':center,'response':resp}
            mm=metric(dev,p);score=mm['nre']+mm['endpoint_ratio'];grid.append(dict(mm,width=w,reg=reg,score=score))
            if best is None or score<best[0]:best=(score,w,reg,pars,mm)
      models[name]=best;devlog[name]=grid
    arrays={'muq':muq,'sdq':sdq,'muh':muh,'sdh':sdh,'full':full,'qc':qc}
    for k,(_,w,reg,pars,mm) in models.items():arrays.update({k+'_w':np.array(w),k+'_reg':np.array(reg),**{k+'__'+n:v for n,v in pars.items()}})
    return arrays,models,devlog
def predict(data,f):
    q,h,y,c,t=feature(data);q=standard(q,f['muq'],f['sdq']);h=standard(h,f['muh'],f['sdh']);full=np.column_stack([q,h]);r={}
    for name in ['history_kernel','paired_kernel']:
        w=float(f[name+'_w']);K=kernel(full,f['full'],w)
        if name=='history_kernel':pred=K@f[name+'__coef']
        else:pred=kernel(q,f['qc'],w)@f[name+'__center']+K@f[name+'__response']
        r[name]=c+pred.reshape(c.shape)
    # Identical prior checkpoint applied to fresh publisher confirmation, as a descriptive comparison.
    ids,z,a,_=data
    d=(ids,z,a,None);qo,ho,_,co,to=old.prep(d)
    pf=np.load(U/'results'/TASK/'weights.npz');means=tuple(pf['mean'+str(i)] for i in range(4));x,u=old.fit_basis(qo,ho,*means);c={k.split('__')[1]:pf[k] for k in pf.files if k.startswith('pair_centered__')}
    r['legacy_pair_centered']=old.predict('pair_centered',c,x,u,co)
    return r
def main():
    global TASK
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--stage',choices=['train','eval'],required=True);arg=p.parse_args();TASK=arg.task
    out=R/'results'/TASK;out.mkdir(exist_ok=True,parents=True)
    if arg.stage=='train':
        tr=read(TASK,'fit');dev=read(TASK,'development')
        assert not set(tr[0])&set(dev[0])
        arr,mod,grid=fit(tr,dev);np.savez_compressed(out/'weights.npz',**arr);(out/'freeze.sha256').write_text(hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest())
        np.savez_compressed(out/'fit_receipt.npz',ids=tr[0],hashes=tr[3],dev_ids=dev[0],dev_hashes=dev[3]);rep={k:dict(m[4],width=m[1],regularization=m[2]) for k,m in mod.items()};(out/'development.json').write_text(json.dumps({'fit_pairs':len(tr[0]),'dev_pairs':len(dev[0]),'metrics':rep,'grid':grid},indent=2));print(TASK,rep,flush=True)
    else:
        assert hashlib.sha256((out/'weights.npz').read_bytes()).hexdigest()==(out/'freeze.sha256').read_text()
        f=np.load(out/'weights.npz');rec=np.load(out/'fit_receipt.npz');reports={}
        for s in ['confirmation','test']:
            d=read(TASK,s);oldn=len(d[0]);seen=set(rec['hashes'])|set(rec['dev_hashes']);seenid=set(rec['ids'])|set(rec['dev_ids'])
            # IDs for public development and test may use alpha-numeric group strings; exact query hash is also checked.
            keep=np.array([i not in seenid and h not in seen for i,h in zip(d[0],d[3])])
            if s=='confirmation':d=tuple(x[keep] for x in d)
            assert len(d[0])>0
            pr=predict(d,f);reports[s]={'pairs':len(d[0]),'before_overlap_filter':oldn,'exact_id_or_query_hash_overlap':int((~keep).sum()),'metrics':{n:metric(d,p) for n,p in pr.items()}}
            *_,cur,tar=feature(d);np.savez_compressed(out/(s+'_predictions.npz'),ids=d[0],hashes=d[3],current=cur,target=tar,**pr)
        (out/'evaluation.json').write_text(json.dumps(reports,indent=2));print(TASK,reports,flush=True)
if __name__=='__main__':main()
