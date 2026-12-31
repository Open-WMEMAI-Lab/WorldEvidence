from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from memory_study import ROOT,COHORTS,WD,interval,update_prob,predict
from physics import ACTIONS,features,outputs
def choose_calibration(data,bank,scale):
    online=data['probe_online_bank']
    pr=data['probe_states'].reshape(20,21,4);pa=data['probe_actions'].reshape(20,20)
    choice=np.empty((9,20),dtype=bool);score=np.empty((9,20,2))
    x=features(pr[:,:4],ACTIONS[pa[:,:4]])
    y=np.concatenate([pr[:,1:5,:2]-pr[:,:4,:2],pr[:,1:5,2:]],axis=-1)
    def observe(w,prob,x,y):
        preds=np.einsum('nd,kdo->nko',x,w)
        pred=np.einsum('nk,nko->no',prob,preds)
        diff=pred-y
        loss=np.linalg.norm(diff[:,:2],axis=-1)+.12*np.linalg.norm(diff[:,2:],axis=-1)
        ll=-.5*np.sum(((preds-y[:,None,:])/scale[None,:,:])**2,axis=2)
        lp=np.log(.94*prob+.06/4)+np.clip(ll,-30,0)
        z=np.exp(lp-lp.max(1,keepdims=True));return loss,z/z.sum(1,keepdims=True)
    for c in range(9):
        pf=np.full((20,4),.25);po=pf.copy();loss=[]
        for j in range(4):
            lf,pf=observe(bank,pf,x[:,j],y[:,j])
            lo,po=observe(online[c],po,x[:,j],y[:,j]);loss.append(np.stack([lf,lo],axis=1))
        sc=np.array(loss).mean(0);score[c]=sc;choice[c]=sc[:,1]<sc[:,0]
    choice=choice.reshape(9,4,5);score=score.reshape(9,4,5,2)
    return choice,score
def job(path):
    path=Path(path)
    with np.load(path) as z:data={k:z[k] for k in z.files}
    with np.load(WD) as w:bank=w['bank'];scale=w['scale']
    choice,scores=choose_calibration(data,bank,scale)
    predictions=data['probe_pred'];target=data['probe_states'][None,:,:,5:,:]
    frozen=predictions[:,0];updated=predictions[:,1]
    gated=np.where(choice[...,None,None],updated,frozen)
    error=np.stack([np.linalg.norm(p[...,:2]-target[...,:2],axis=-1)*1000 for p in [frozen,updated,gated]],axis=1)
    root=ROOT/'gate_runs'/path.parent.name;root.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(root/path.name,choice=choice,score=scores,errors_mm=error)
    return path.parent.name,path.stem,error.mean(axis=(2,3,4)),choice.mean(axis=(1,2))
def main():
    paths=[str(p) for c in COHORTS for p in sorted((ROOT/'runs'/c).glob('*.npz')) if not p.name.endswith('.tmp.npz')]
    assert len(paths)==60,len(paths)
    with ProcessPoolExecutor(max_workers=2) as ex:rows=list(ex.map(job,paths))
    results={}
    for c in COHORTS:
        subset=[r for r in rows if r[0]==c];vals=np.array([r[2] for r in subset]);choices=np.array([r[3] for r in subset])
        results[c]=dict(contexts=len(subset),methods=['frozen_bank','online_bank','calibrated_bank'],checkpoint_error_mean_mm=vals.mean(0).tolist(),adapted_selection_fraction=choices.mean(0).tolist(),final_gate_minus_frozen_mm=interval(vals[:,-1,2]-vals[:,-1,0]),final_gate_minus_online_mm=interval(vals[:,-1,2]-vals[:,-1,1]),gate_change_mm=interval(vals[:,-1,2]-vals[:,0,2]))
    (ROOT/'gate_runs/results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
