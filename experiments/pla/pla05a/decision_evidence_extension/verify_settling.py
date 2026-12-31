"""Verify every candidate and every acquired transition, including policy scores."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,copy,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from physics import make_model,state,features,outputs,step,risk_trace,ACTIONS
from settling_evidence import ROOT,P,ARMS,spec,reset,fit_bank,predict_menu,PAIRS
def verify(path):
    seed=int(path.stem);dom=path.parent.name
    with np.load(path) as z:
        params,xy,goals,probes=spec(seed)
        for k,v in [('params',params),('xy',xy),('goals',goals),('probe_arm_names',ARMS[1:])]:assert np.array_equal(z[k],v),(path,k)
        m=make_model(params,dom);d=reset(m,xy);s0=state(d);assert np.array_equal(s0,z['initial'])
        controls=0;maxdiff=0.;risks=[];ends=[];recorded_menu=z['menu_traces'];recorded_probe=z['probe_traces']
        for i,(a,b) in enumerate(PAIRS):
            q=copy.copy(d);risk=np.zeros(3,bool)
            for k,u in enumerate((int(a),int(b),0,0,0,0,0,0)):
                tr=step(m,q,ACTIONS[u]);diff=float(np.max(np.abs(tr-recorded_menu[i,k])));maxdiff=max(maxdiff,diff);assert diff<=1e-9,(path,i,k,diff)
                r,_=risk_trace(tr);risk|=r.astype(bool);controls+=1
            risks.append(risk);ends.append(state(q))
        risks=np.array(risks);ends=np.array(ends);assert np.array_equal(risks,z['menu_risks']);assert np.allclose(ends,z['menu_endpoints'],atol=1e-9,rtol=0)
        tc=np.stack([np.linalg.norm(ends[:,:2]-g,axis=-1)+.12*np.linalg.norm(ends[:,2:],axis=-1)+5*risks.any(1) for g in goals]);assert np.allclose(tc,z['true_cost'],atol=1e-9,rtol=0)
        w=np.load(ROOT/'weights.npz');W=w['bank'];scale=w['scale']
        for i,arm in enumerate(ARMS):
            if arm=='source_only':Wc,pr=fit_bank(W,scale,None,None);assert not z['probe_risk'][0]
            else:
                q=reset(m,xy);xs=[];ys=[];rr=np.zeros(3,bool);acts=z['probe_actions'][i-1];assert np.array_equal(acts,probes[arm])
                for k,a in enumerate(acts):
                    s=state(q);tr=step(m,q,ACTIONS[a]);diff=float(np.max(np.abs(tr-recorded_probe[i-1,k])));maxdiff=max(maxdiff,diff);assert diff<=1e-9;xs.append(features(s,ACTIONS[a]));ys.append(outputs(s,state(q)));r,_=risk_trace(tr);rr|=r.astype(bool);controls+=1
                assert rr.any()==z['probe_risk'][i]
                Wc,pr=fit_bank(W,scale,np.stack(xs),np.stack(ys))
            assert np.allclose(Wc,z['model_weights'][i],atol=1e-9,rtol=0) and np.allclose(pr,z['probabilities'][i],atol=1e-9,rtol=0)
            end,r=predict_menu(s0,Wc,pr)
            pred=np.stack([pr@np.nan_to_num(np.linalg.norm(end[...,:2]-g,axis=-1)+.12*np.linalg.norm(end[...,2:],axis=-1)+5*r,nan=1e6,posinf=1e6,neginf=1e6) for g in goals])
            assert np.allclose(pred,z['predicted_cost'][i],atol=1e-9,rtol=0) and np.array_equal(np.argmin(pred,1),z['selected'][i]),(path,arm)
        return {'path':dom+'/'+path.name,'controls':controls,'microsteps':controls*30,'max_abs_state_error':maxdiff,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    paths=sorted((a.out/'episodes').glob('*/*.npz'));expect={(c,s) for c in P['domains'] for s in P['development_seeds']+P['test_seeds']};assert {(p.parent.name,int(p.stem)) for p in paths}==expect
    rs=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,v in enumerate(ex.map(verify,paths),1):
            rs.append(v)
            if i%4==0:print(f'checked {i}/{len(paths)}',flush=True)
    data={'contexts':len(rs),'native_controls':sum(x['controls'] for x in rs),'native_microsteps':sum(x['microsteps'] for x in rs),'max_abs_state_error':max(x['max_abs_state_error'] for x in rs),'records':rs}
    (a.out/'verification.json').write_text(json.dumps(data,indent=2)+'\n');print({k:v for k,v in data.items() if k!='records'})
if __name__=='__main__':main()
