"""Compare fixed augmentation and duplication on the untouched fourth publisher training fragment after the Public Test analysis. Apply attenuation 0.72 as a photometric intervention."""
import run as r, numpy as np, json, pathlib, subprocess, hashlib
from scipy.linalg import solve
from PIL import Image
from io import BytesIO
from lance.file import LanceFileReader
R=r.R;task='cube_gripper_carry';out=R/'results'/task/'brightness_confirmation';out.mkdir(parents=True,exist_ok=True)
def fetch_fresh():
    rows=sorted([x for x in r.MAN if x.get('component')==task and x.get('split')=='training' and '/data/' in x['path']],key=lambda x:x['path'])
    row=rows[3];p=r.BASE/'data'/row['path']
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        subprocess.check_call(['curl','--http1.1','-fL','--retry','1','--max-time','180','--max-filesize',str(row['bytes']),'-o',str(p),f'https://huggingface.co/datasets/ag6666/ContextWorld/resolve/{r.REV}/'+row['path']])
    return p,r.verified(p)
def transform(im,task):
    # Training attenuates with .6; untouched confirmation uses new .72 factor.
    return r.descriptor(im,task),r.descriptor(np.clip(np.round(im.astype(float)*.72),0,255).astype(np.uint8),task)
def train():
    tr=r.load(task,'training');dv=r.load(task,'development')
    q,h,y,_,_=r.features(tr); qdark,hdark,_,_,_=r.features(tr,'dark_history')
    # Fixed existing direct-history recipe (Development-selected in original protocol).
    wold=np.load(R/'results'/task/'weights.npz')
    w=float(wold['history_kernel_w']);reg=float(wold['history_kernel_reg'])
    # Identical model family, fixed regularizer; duplicate clean data (control)
    # vs one clean and one attenuated sample, equal rows and targets.
    # Use shared normalization fit on unaugmented data for both models.
    muq=q.mean(0);sdq=np.maximum(q.std(0),.001);muh=h.mean(0);sdh=np.maximum(h.std(0),.001)
    qn=r.scale(q,muq,sdq);hn=r.scale(h,muh,sdh);hd=r.scale(hdark,muh,sdh)
    x=np.column_stack([qn,hn]);xd=np.column_stack([qn,hd])
    arrays={'muq':muq,'sdq':sdq,'muh':muh,'sdh':sdh,'width':w,'regularization':reg}
    for k,xx in [('duplicate_clean',np.concatenate([x,x])),('augment_dark',np.concatenate([x,xd]))]:
        G=r.kernel(xx,xx,w)
        C=solve(G+reg*np.eye(len(G)),np.concatenate([y,y]),assume_a='pos')
        arrays[k+'_x']=xx;arrays[k+'_coef']=C
    np.savez_compressed(out/'weights.npz',**arrays);(out/'freeze.sha256').write_text(r.digest_file(out/'weights.npz'))
    np.savez_compressed(out/'fit_hashes.npz',train_hash=tr['hashes'],dev_hash=dv['hashes'],train_ids=tr['ids'],dev_ids=dv['ids'])
def evaluate():
    assert r.digest_file(out/'weights.npz')==(out/'freeze.sha256').read_text()
    p,rec=fetch_fresh()
    # Read no fresh image until method frozen.
    r.encode=transform
    data=r.decode(LanceFileReader(str(p)).read_all().to_table(),task,'fresh fourth source fragment')
    seen=np.load(out/'fit_hashes.npz');test=np.load(R/'results'/task/'test_predictions.npz')
    assert not set(data['hashes'])&(set(seen['train_hash'])|set(seen['dev_hash'])|set(test['hashes']))
    ids=set(data['ids'])&(set(seen['train_ids'])|set(seen['dev_ids'])|set(test['ids']))
    assert not ids
    f=np.load(out/'weights.npz');preds={};m={}
    for method in ['duplicate_clean','augment_dark']:
        for mode in ['clean','dark_history']:
            q,h,_,c,t=r.features(data,mode)
            x=np.column_stack([r.scale(q,f['muq'],f['sdq']),r.scale(h,f['muh'],f['sdh'])])
            pred=c+(r.kernel(x,f[method+'_x'],float(f['width']))@f[method+'_coef']).reshape(c.shape)
            name=method+'__'+mode
            preds[name]=pred;m[name]=r.metrics(data['ids'],pred,t,c,verify=True)
    np.savez_compressed(out/'predictions.npz',ids=data['ids'],query_hash=data['hashes'],current=c,target=t,**preds)
    result={'source':rec,'pairs':len(data['ids']),'train_attenuation':.6,'fresh_attenuation':.72,'metrics':m,'scope':'fresh within-task publisher fragment, novel photometric stress only; not physical OOD or original paper protocol'}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
 import sys
 if sys.argv[1]=='fit':train()
 else:evaluate()
