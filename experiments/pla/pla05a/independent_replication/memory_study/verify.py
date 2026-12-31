"""Independent raw trace and metric recomputation of matched-stream experiments."""
import argparse,json,sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT.parent))
from physics import make_model,start,switch,state,step,risk_trace,ACTIONS,features
from native import macro
from replicate import context,SEQ
from memory_study import P,COHORTS,ARMS,HORIZONS,WD,evaluate,summarize
def exact(a,b):np.testing.assert_array_equal(a,b)
def verify_context(path):
    with np.load(path) as z:
        data={k:z[k] for k in z.files}
    seed=int(data['seed']);cohort=str(data['cohort'])
    order,params,domain,init,goals=context(seed,cohort)
    for k,v in [('order',order),('params',params),('domain',domain),('init',init),('goals',goals)]:exact(data[k],v)
    models=[make_model(p,domain) for p in params]
    m=models[SEQ[0]];d=start(m,init)
    length=int(data['length']);pause=int(data['pause'])
    na=len(data['stream_actions']);exact(state(d),data['stream_states'][0]);python_checks=0
    for j in range(8):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        for k in range(length):
            i=j*length+k;a=int(data['stream_actions'][i])
            assert int(data['stream_mode'][i])==int(SEQ[j])
            assert int(data['stream_cue'][i])==(int(order[SEQ[j]])+(cohort=='cue_shift'))%4
            if k>=length-pause:assert a==0
            else:
                s=state(d);f=12*(goals[j]-s[:2])-2*s[2:]
                f=f*min(1,3/max(np.linalg.norm(f),1e-8));assert a==int(np.argmin(np.linalg.norm(ACTIONS-f,axis=1)))
            if k in (0,length-1):
                tr=step(m,d,ACTIONS[a]);r=risk_trace(tr)[0];python_checks+=1
            else:tr,r=macro(m,d,a,True)
            exact(tr,data['stream_traces'][i]);exact(r,data['stream_risk'][i]);exact(state(d),data['stream_states'][i+1])
    for k,m in enumerate(models):
        for e in range(5):
            d=start(m,data['probe_initial'][k,e]);exact(state(d),data['probe_states'][k,e,0])
            for j,a in enumerate(data['probe_actions'][k,e]):
                if j in (0,19):
                    tr=step(m,d,ACTIONS[a]);python_checks+=1
                else:tr,_=macro(m,d,int(a),True)
                exact(tr,data['probe_traces'][k,e,j]);exact(state(d),data['probe_states'][k,e,j+1])
    # Replay weights and prediction path from raw observations; no saved predictions read by evaluator.
    expected=evaluate(data)
    for key,val in expected.items():exact(val,data[key])
    # Independently compute endpoint metric quantities from stored raw arrays.
    p=data['probe_pred'];target=data['probe_states'][None,None,:,:,5:,:]
    dx=p[...,0]-target[...,0];dy=p[...,1]-target[...,1]
    err=np.hypot(dx,dy)*1000
    checkpoint=err.mean(axis=(2,3,4))
    # Independently reconstruct forecast endpoints, target arrays and switch labels.
    ft=data['forecast_target'];q=data['forecast_start'];true=data['stream_states'][q[:,None]+HORIZONS[None,:]]
    exact(ft,true)
    regime=data['stream_mode'];switches=np.stack([np.any(regime[q[:,None]+np.arange(h)[None,:]]!=regime[q,None],axis=1) for h in HORIZONS],axis=1)
    exact(switches,data['forecast_switched'])
    return dict(cohort=cohort,seed=seed,stream_macros=na,probe_macros=400,python_checks=python_checks,probe_rows=int(err.size),forecast_rows=int(np.prod(data['forecast_pred'].shape[:-1])),retention_context_mm=checkpoint.tolist())
def main():
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=ROOT/'runs');a.add_argument('--workers',type=int,default=2);args=a.parse_args()
    root=args.output.resolve();paths=[p for c in COHORTS for p in sorted((root/c).glob('*.npz')) if not p.name.endswith('.tmp.npz')]
    assert len(paths)==60,len(paths)
    rows=[];t0=__import__('time').time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,row in enumerate(ex.map(verify_context,paths),1):
            rows.append(row)
            if i%6==0:print(f'{i}/60 independently replayed; {__import__("time").time()-t0:.1f}s',flush=True)
    # Paired physical cue-control check: streams and probes agree byte-wise as arrays.
    for s in P['seeds_nominal']:
        with np.load(root/'ID'/f'{s}.npz') as x,np.load(root/'cue_shift'/f'{s}.npz') as y:
            for key in ['stream_actions','stream_states','stream_traces','stream_risk','probe_actions','probe_states','probe_traces']:
                exact(x[key],y[key])
            exact((x['stream_cue']+1)%4,y['stream_cue'])
            for key in ['probe_pred','forecast_pred']:
                exact(x[key][:,:4],y[key][:,:4])
    # Verify original training fit lineage independent of saved weights.
    with np.load(ROOT.parent/'run/train.npz') as tr,np.load(ROOT.parent/'run/development.npz') as dev,np.load(WD) as w:
        X=tr['x'];Y=tr['y'];d=X.shape[1]
        p=np.linalg.solve(X.T@X+.03*np.eye(d),X.T@Y);np.testing.assert_allclose(p,w['pooled'],rtol=1e-11,atol=1e-11)
        for k in range(4):
            take=tr['mode']==k;xx=X[take];yy=Y[take];pred=np.linalg.solve(xx.T@xx+.03*np.eye(d),xx.T@yy);np.testing.assert_allclose(pred,w['bank'][k],rtol=1e-11,atol=1e-11)
            take=dev['mode']==k;res=dev['x'][take]@pred-dev['y'][take];scale=np.maximum(np.sqrt(np.mean(res*res,axis=0)),[.005,.005,.05,.05]);np.testing.assert_allclose(scale,w['scale'][k],rtol=1e-11,atol=1e-11)
    results=json.loads((root/'results.json').read_text());recomputed=summarize(root);assert results==recomputed
    for c in COHORTS:
        ep=np.array([r['retention_context_mm'] for r in rows if r['cohort']==c])
        for i,arm in enumerate(ARMS):
            np.testing.assert_allclose(ep[:,:,i].mean(0),results[c]['retention'][arm]['checkpoint_mean_mm'],rtol=1e-12,atol=1e-12)
    report=dict(contexts=60,stream_macros=sum(r['stream_macros'] for r in rows),probe_macros=sum(r['probe_macros'] for r in rows),python_checks=sum(r['python_checks'] for r in rows),probe_rows=sum(r['probe_rows'] for r in rows),forecast_rows=sum(r['forecast_rows'] for r in rows),cue_pairs=12,raw_native_exact=True,source_weight_refit=True,weight_and_prediction_replay_exact=True,metrics_recomputed=True,results_sha256=hashlib.sha256((root/'results.json').read_bytes()).hexdigest())
    (root/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
