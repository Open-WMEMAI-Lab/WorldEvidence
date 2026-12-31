"""Official AdaJEPA predictor-only intervention; frozen visual representation for every arm."""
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
    meta.update(adaptation=P['adaptation'],adaptable_parameters=sum(x.numel() for x in trainer._ada_predictor_params),protocol_sha256=digest(HERE/'protocol.json'))
    (a.out/f'identity_{a.split}_{a.part}.json').write_text(json.dumps(meta,indent=2)+'\n')
    for seed in P[a.split+'_seeds'][a.part::a.parts]:
        dest=a.out/f'{seed}.npz'
        if dest.exists():continue
        start=time.perf_counter()
        with np.load(a.data/f'{seed}.npz') as z:d={k:z[k] for k in z.files}
        trainer.reset();wm.eval()
        for t,v in trainer._snapshot:assert torch.equal(t,v)
        # Reserve endpoint embeddings for scoring and independent calibration.
        qv=d['query_visual'];qp=d['query_proprio'];nr,nc,nt=qv.shape[:3]
        with torch.no_grad():
            ve=[];pe=[]
            # flatten frames; keep all model-stride observations for metric across horizon
            v=qv.reshape(nr*nc*nt,*qv.shape[3:]);p0=qp.reshape(nr*nc*nt,-1)
            for i in range(0,len(v),16):
                z=wm.encode_obs(prepare(pre,v[i:i+16,None],p0[i:i+16,None],a.device))
                ve.append(z['visual'].flatten(2).cpu().numpy()[:,0]);pe.append(z['proprio'].flatten(2).cpu().numpy()[:,0])
            actual_v=np.concatenate(ve).reshape(nr,nc,nt,-1);actual_p=np.concatenate(pe).reshape(nr,nc,nt,-1)
        out=dict(actual_visual=actual_v,actual_proprio=actual_p,data_sha256=digest(a.data/f'{seed}.npz'))
        if a.split!='calibration':
            init=prepare(pre,qv[0,:,0:1],qp[0,:,0:1],a.device)
            qa=pre.normalize_actions(torch.from_numpy(d['query_action'])).reshape(nc,-1,10).float().to(a.device)
            sa=pre.normalize_actions(torch.from_numpy(d['support_action'])[None]).reshape(1,-1,10).float().to(a.device)
            sa_bad=torch.roll(sa,3,dims=1)
            assert not torch.equal(sa,sa_bad)
            assert torch.equal(sa.sort(dim=1).values,sa_bad.sort(dim=1).values)
            ss=[prepare(pre,d['support_visual'][r:r+1],d['support_proprio'][r:r+1],a.device) for r in range(4)]
            pred_v=[];pred_p=[];losses=[];updates=[]
            for i in range(9):
                trainer.reset();wm.eval()
                for t,v in trainer._snapshot:assert torch.equal(t,v)
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                if i:
                    r=(i-1)%4;act=sa if i<=4 else sa_bad
                    loss=trainer.finetune([ss[r]],[act],merge=False)
                    assert len(loss)==1 and np.isfinite(loss).all()
                    delta=float(sum((t-v).square().sum().item() for t,v in trainer._snapshot))
                    losses.append(loss[0]);updates.append(delta)
                else:losses.append(0.);updates.append(0.)
                with torch.no_grad():
                    pred,_=wm.rollout(obs_0=init,act=qa)
                    pred_v.append(pred['visual'].flatten(2).cpu().numpy());pred_p.append(pred['proprio'].flatten(2).cpu().numpy())
            out.update(predicted_visual=np.stack(pred_v),predicted_proprio=np.stack(pred_p),adaptation_losses=np.array(losses),adaptation_delta_sq=np.array(updates))
            trainer.reset();wm.eval()
            for t,v in trainer._snapshot:assert torch.equal(t,v)
        assert all(np.isfinite(v).all() for v in out.values() if isinstance(v,np.ndarray))
        np.savez_compressed(dest,**out);print('NATIVE_COMPLETE',a.split,seed,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':main()
