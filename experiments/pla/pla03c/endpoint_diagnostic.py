"""Exploratory analysis of terminal latent objectives and rollout errors, using the terminal objective separately from the staged objective."""
import argparse,json,time
from pathlib import Path
import numpy as np
from followup import HERE,P,load_case
from native_mpc import CFG,env_class
from previous_native_loader import load_native
def main():
    import torch
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--threads',type=int,default=1);p.add_argument('--device',default='cpu');p.add_argument('--out',type=Path,default=HERE/'results'/'endpoint_diagnostic');a=p.parse_args()
    torch.set_num_threads(a.threads)
    cfg=dict(checkpoint_sha256=CFG['checkpoint_sha256'],frameskip=5,commit=CFG['source_commits']['ada'])
    wm,pre,_,meta=load_native(a.source,a.checkpoint,HERE/'recovered_training_config.yaml',cfg,a.device,'ada');wm.eval()
    from planning.objectives import create_objective_fn
    obj=create_objective_fn(1,2,'last');vis=create_objective_fn(0,2,'last')
    a.out.mkdir(parents=True,exist_ok=True)
    for m in json.loads((HERE/'paired_goals'/'receipt.json').read_text()):
        if not m['accepted']:continue
        seed,shape=m['seed'],m['shape'];c,d=load_case(m)
        if (a.out/f'{seed}.json').exists():continue
        with torch.no_grad():
            init={k:v.to(a.device) for k,v in pre.transform_obs(c['obs0']).items()}
            target=wm.encode_obs({k:v.to(a.device) for k,v in pre.transform_obs(c['obsg']).items()})
            acts=pre.normalize_actions(torch.from_numpy(d['actions'])).reshape(32,8,10).to(a.device)
            pscore=[];pv=[];pp=[]
            for b in acts.split(4):
                v={k:x.repeat(len(b),*([1]*(x.ndim-1))) for k,x in init.items()};pred,_=wm.rollout(obs_0=v,act=b)
                pscore.extend(obj(pred,target).cpu().numpy().tolist());pv.extend(vis(pred,target).cpu().numpy().tolist())
                pp.extend((pred['proprio'][:,-1:]-target['proprio']).square().flatten(1).mean(1).cpu().numpy().tolist())
            rows={}
            for branch in CFG['branches']:
                e=env_class()(shape,branch);end={'visual':[],'proprio':[]}
                try:
                    for j,u in enumerate(d['actions']):
                        o,s=e.rollout(seed,c['init'],u)
                        np.testing.assert_allclose(s,d[branch][j],rtol=0,atol=1e-5)
                        for k in end:end[k].append(o[k][-1:])
                        e.receipts.clear()
                finally:e.close()
                ep={k:np.stack(v) for k,v in end.items()}
                enc={k:[] for k in target}
                for i in range(0,32,4):
                    z=wm.encode_obs({k:v.to(a.device) for k,v in pre.transform_obs({k:v[i:i+4] for k,v in ep.items()}).items()})
                    for k in enc:enc[k].append(z[k])
                enc={k:torch.cat(v) for k,v in enc.items()}
                rows[branch]={'actual_combined':obj(enc,target).cpu().numpy().tolist(),'actual_visual':vis(enc,target).cpu().numpy().tolist(),'actual_proprio':(enc['proprio']-target['proprio']).square().flatten(1).mean(1).cpu().numpy().tolist(),'true_object_error':np.linalg.norm(d[branch][:,-1,2:4]-c['goal'][2:4],axis=-1).tolist()}
            (a.out/f'{seed}.json').write_text(json.dumps(dict(seed=seed,shape=shape,predicted_combined=pscore,predicted_visual=pv,predicted_proprio=pp,branches=rows),indent=2,allow_nan=False)+'\n')
            print('ENDPOINT_DIAGNOSTIC_COMPLETED',seed,flush=True)
if __name__=='__main__':main()
