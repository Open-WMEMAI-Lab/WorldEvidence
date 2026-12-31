"""Explore retrospective V9 calibration."""
import argparse
import json
from pathlib import Path
import numpy as np
from .real_v9 import basis, digest, write, SEEDS
from .audit_v9 import transform

def blend(vp,tp,vy,vs,ts):
    grid=np.array([(i/4,j/4) for i in range(5) for j in range(5-i)])
    def fit(mask):
        return grid[np.argmin([np.linalg.norm(w[0]*vp[mask,0]+w[1]*vp[mask,1]-vy[mask],axis=-1).mean() for w in grid])]
    g=fit(np.ones(len(vy),bool))
    base=g[0]*tp[:,0]+g[1]*tp[:,1]
    edges=[np.unique(np.quantile(vs[:,i],[.25,.5,.75])) for i in range(2)]
    def bins(x):
        return np.column_stack([np.searchsorted(edges[i],x[:,i],side='right') for i in range(2)])
    vb,tb=bins(vs),bins(ts)
    pred=base.copy()
    cells=[]
    for cell in np.unique(vb,axis=0):
        mv=(vb==cell).all(1); mt=(tb==cell).all(1)
        if mv.sum()<128: continue
        w=fit(mv)
        pred[mt]=w[0]*tp[mt,0]+w[1]*tp[mt,1]
        cells.append(dict(bin=cell.tolist(),weights=w.tolist(),validation_count=int(mv.sum())))
    return base,pred,dict(global_weights=g.tolist(),edges=[e.tolist() for e in edges],cells=cells)

def run(data,results,out):
    prep=json.loads((data/'prepared.json').read_text())
    complete=json.loads((results/'complete.json').read_text())
    contract=json.loads((results/'contract.json').read_text())
    if digest(data/'windows.npz')!=prep['windows_sha'] or digest(data/'prepared.json')!=contract['prepared_sha'] or digest(results/'contract.json')!=complete['contract_sha']:
        raise RuntimeError('Original V9 source contract mismatch')
    with np.load(data/'windows.npz',allow_pickle=False) as z: d={k:z[k] for k in z.files}
    rows={}
    for f in contract['folds']:
        r,v=f['test'],f['validation']; root=results/f'robot-{r}'
        m=json.loads((root/'complete.json').read_text())
        if digest(root/'predictions.npz')!=m['predictions_sha']: raise RuntimeError('Original prediction bytes changed')
        with np.load(root/'predictions.npz',allow_pickle=False) as a:
            va,te=a['validation'],a['test']
            np.testing.assert_array_equal(va,np.flatnonzero(d['robot']==v))
            np.testing.assert_array_equal(te,np.flatnonzero(d['robot']==r))
            x=transform(d['x'][va],a['x_mean'],a['x_std'],a['x_pca'])
            u=transform(d['a'][va],a['a_16_mean'],a['a_16_std'],a['a_16_pca'])
            vp,tp=[],[]
            for name in ('full','conditional'):
                vp.append(np.mean([basis(x,u,s,False)@a[f'beta_{name}_{s}_16'] for s in SEEDS],axis=0))
                tp.append(np.mean([a[f'prediction_{name}_{s}'][:,-1] for s in SEEDS],axis=0))
            vp=np.stack(vp,axis=1);tp=np.stack(tp,axis=1)
            def features(ids,p):
                return np.column_stack((np.linalg.norm(d['x'][ids,132:135],axis=1),np.linalg.norm(p[:,0],axis=1)))
            g,c,params=blend(vp,tp,d['y'][va,-1],features(va,vp),features(te,tp))
            y=d['y'][te,-1]
            methods=dict(persistence=np.zeros_like(y),full_ensemble=tp[:,0],conditional_ensemble=tp[:,1],global_blend=g,binned_blend=c)
            rows[str(r)]=dict(error_mm={k:float(1000*np.linalg.norm(p-y,axis=1).mean()) for k,p in methods.items()},calibration=params)
    macro={k:float(np.mean([v['error_mm'][k] for v in rows.values()])) for k in next(iter(rows.values()))['error_mm']}
    write(out,dict(status='retrospective_v9_calibration',per_robot=rows,macro_mm=macro,limits='Posthoc on previously inspected Push test outcomes. No causal or safety claim.'))
    print(out.read_text(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','results','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.data,a.results,a.out)
