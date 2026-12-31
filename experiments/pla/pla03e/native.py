"""Evaluate AdaJEPA sequential updates against the matched-weight control."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
from previous_native_loader import load_native,digest
HERE=Path(__file__).parent;P=json.loads((HERE/'protocol.json').read_text())
def prepare(pre,visual,proprio,device):
    return {k:v.float().to(device) for k,v in pre.transform_obs({'visual':visual,'proprio':proprio}).items()}
def main():
    import torch
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,default=HERE/'data');p.add_argument('--out',type=Path,default=HERE/'native');p.add_argument('--split',choices=['development','calibration','test'],required=True);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);a=p.parse_args()
    torch.set_num_threads(a.threads)
    wm,pre,Trainer,meta=load_native(a.source,a.checkpoint,HERE/'recovered_training_config.yaml',P,a.device,'ada')
    wm.eval();trainer=Trainer(wm,**P['adaptation'])
    a.out.mkdir(parents=True,exist_ok=True)
    meta.update(adaptation=P['adaptation'],adaptable_parameters=sum(x.numel() for x in trainer._ada_predictor_params),protocol_sha256=digest(HERE/'protocol.json'),optimizer_reset_each_call=True)
    (a.out/f'identity_{a.split}_{a.part}.json').write_text(json.dumps(meta,indent=2)+'\n')
    def snap():return [t.detach().clone() for t,_ in trainer._snapshot]
    @torch.no_grad()
    def restore(vals):
        for (t,_),v in zip(trainer._snapshot,vals):t.copy_(v)
        assert all(torch.equal(t,v) for (t,_),v in zip(trainer._snapshot,vals))
        wm.eval()
    def norm(a,b):return float(sum((x-y).square().sum().item() for x,y in zip(a,b)))
    base=[v for _,v in trainer._snapshot]
    for seed in P[a.split+'_seeds'][a.part::a.parts]:
        dest=a.out/f'{seed}.npz'
        if dest.exists():continue
        start=time.perf_counter();d=dict(np.load(a.data/f'{seed}.npz'))
        restore(base)
        qv,qp=d['query_visual'],d['query_proprio'];nr,nc,nt=qv.shape[:3]
        with torch.no_grad():
            ve=[];pe=[];v=qv.reshape(nr*nc*nt,*qv.shape[3:]);p0=qp.reshape(nr*nc*nt,-1)
            for i in range(0,len(v),16):
                z=wm.encode_obs(prepare(pre,v[i:i+16,None],p0[i:i+16,None],a.device))
                ve.append(z['visual'].flatten(2).cpu().numpy()[:,0]);pe.append(z['proprio'].flatten(2).cpu().numpy()[:,0])
            actual_v=np.concatenate(ve).reshape(nr,nc,nt,-1);actual_p=np.concatenate(pe).reshape(nr,nc,nt,-1)
        out=dict(actual_visual=actual_v,actual_proprio=actual_p,data_sha256=digest(a.data/f'{seed}.npz'))
        if a.split!='calibration':
            init=prepare(pre,qv[0,:,0:1],qp[0,:,0:1],a.device)
            qa=pre.normalize_actions(torch.from_numpy(d['query_action'])).reshape(nc,-1,10).float().to(a.device)
            @torch.no_grad()
            def predict():
                pred,_=wm.rollout(obs_0=init,act=qa)
                return pred['visual'].flatten(2).cpu().numpy(),pred['proprio'].flatten(2).cpu().numpy()
            frozen=predict();carry=base;vis=[];prop=[];losses=[];updates=[];counts=[]
            for p,r0 in enumerate(d['phase_regime']):
                r=int(r0);ss=d['support_visual'][p];sp=d['support_proprio'][p]
                sa=[pre.normalize_actions(torch.from_numpy(x)[None]).reshape(1,-1,10).float().to(a.device) for x in d['support_action'][p]]
                assert not torch.equal(sa[0],sa[1])
                assert torch.equal(sa[0].sort(dim=1).values,sa[1].sort(dim=1).values)
                # observation frames of each actual history paired for every update.
                obs=[[prepare(pre,ss[k,j:j+1],sp[k,j:j+1],a.device) for j in range(2)] for k in range(4)]
                def update(reg,swap=False,reps=1):
                    ll=[]
                    for step in range(reps):
                        random.seed(int(seed)+p*100+step);np.random.seed(int(seed)+p*100+step);torch.manual_seed(int(seed)+p*100+step)
                        m=trainer.finetune(obs[reg],sa[::-1] if swap else sa,merge=False)
                        assert len(m)==1 and np.isfinite(m[0]);ll.extend(m)
                    wm.eval();return ll
                rows=[];prs=[];ls=[];ds=[];ns=[]
                for arm in P['arms']:
                    if arm=='pre':
                        restore(carry);pred=predict();ll=[];delta=0.
                    else:
                        start_weights=base if arm in ['reset_current','budget_matched_current_repeat'] else carry
                        restore(start_weights)
                        reg=r^1 if arm=='cross_damping' else r^2 if arm=='cross_friction' else r
                        ll=update(reg,arm=='swapped_actions',p+1 if arm=='budget_matched_current_repeat' else 1)
                        delta=norm(snap(),start_weights);pred=predict()
                        if arm=='matched_carry':matched=snap()
                    rows.append(pred[0]);prs.append(pred[1]);ls.append(float(np.mean(ll)) if ll else 0.);ds.append(delta);ns.append(len(ll))
                carry=matched;restore(carry)
                vis.append(rows);prop.append(prs);losses.append(ls);updates.append(ds);counts.append(ns)
            out.update(frozen_visual=frozen[0],frozen_proprio=frozen[1],predicted_visual=np.array(vis),predicted_proprio=np.array(prop),losses=np.array(losses),update_delta_sq=np.array(updates),update_counts=np.array(counts))
            restore(base)
        assert all(np.isfinite(v).all() for v in out.values() if isinstance(v,np.ndarray))
        np.savez_compressed(dest,**out);print('NATIVE_COMPLETE',a.split,seed,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
