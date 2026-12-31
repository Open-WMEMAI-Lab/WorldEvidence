"""Evaluate the prespecified follow-up on the model-independent joint-feasibility cohort."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from native_mpc import CFG,env_class,run_arm,controls,native_success,objerr,angle,digest
from previous_native_loader import load_native
HERE=Path(__file__).parent
P=json.loads((HERE/'followup_protocol.json').read_text())
def load_case(meta):
    seed,shape=meta['seed'],meta['shape']
    with np.load(HERE/'paired_goals'/f'{seed}.npz') as z:
        d={k:z[k] for k in z.files}
    assert digest(HERE/'paired_goals'/f'{seed}.npz')==P['input_hashes'][str(seed)]
    # The original generator used float64 random initial conditions. The native
    # evaluator must receive exactly those rather than a rounded recorded state.
    rng=np.random.default_rng(seed);cx,cy=rng.uniform(195,245),rng.uniform(210,295)
    init=np.array([cx-65,cy+rng.uniform(-10,10),cx,cy,rng.uniform(-.25,.25),0,0])
    goal=d['goal_state']; E=env_class(); observations={}
    for branch in CFG['branches']:
        e=E(shape,branch)
        try:
            o,s=e.rollout(seed,init,d[f'reference_{branch}_actions'])
            np.testing.assert_allclose(s,d[f'reference_{branch}'],rtol=0,atol=1e-5)
            assert native_success(s[-1],goal)
            if branch=='stable':
                np.testing.assert_array_equal(o['visual'][-1],d['goal_visual'])
                np.testing.assert_allclose(o['proprio'][-1],d['goal_proprio'],rtol=0,atol=1e-5)
                observations={'obs0':{k:v[0:1][None] for k,v in o.items()},'obsg':{k:v[-1:][None] for k,v in o.items()}}
        finally:e.close()
    return dict(init=init,goal=goal,**observations,reference_actions=d['reference_stable_actions'],
      reference_stable=d['reference_stable'],reference_reversal=d['reference_reversal'],
      reference_contacts_stable=d['stable_contacts'][meta['stable_candidate']],
      reference_contacts_reversal=d['reversal_contacts'][meta['reversal_candidate']],attempt=0),d
def menu_score(wm,pre,c,d,device,out,meta):
    import torch
    from planning.objectives import create_objective_fn
    obs={k:v.to(device) for k,v in pre.transform_obs(c['obs0']).items()}
    goal={k:v.to(device) for k,v in pre.transform_obs(c['obsg']).items()}
    with torch.no_grad():
        target=wm.encode_obs(goal)
        acts=pre.normalize_actions(torch.from_numpy(d['actions'])).reshape(32,8,10).to(device)
        scores=[];vis=[];prop=[]
        for batch in acts.split(4):
            init={k:v.repeat(len(batch),*([1]*(v.ndim-1))) for k,v in obs.items()}
            pred,_=wm.rollout(obs_0=init,act=batch)
            scores.extend(create_objective_fn(1,2,'staged')(pred,target).cpu().numpy().tolist())
            vis.extend(create_objective_fn(0,2,'staged')(pred,target).cpu().numpy().tolist())
            q=(pred['proprio'][:,-1]-target['proprio'][:,-1]).square()
            prop.extend(q.flatten(1).mean(1).cpu().numpy().tolist())
    true={branch:np.linalg.norm(d[branch][:,-1,2:4]-c['goal'][2:4],axis=-1).tolist() for branch in CFG['branches']}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(seed=meta['seed'],shape=meta['shape'],combined=scores,visual=vis,proprio=prop,true_object_error=true),indent=2,allow_nan=False)+'\n')
def main():
    import torch
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--backend',choices=['ada','optta'],required=True);p.add_argument('--arms',nargs='+',required=True);p.add_argument('--threads',type=int,default=2);p.add_argument('--device',default='cpu');p.add_argument('--out',type=Path,default=HERE/'results');p.add_argument('--budget',choices=['base','high'],default='base');p.add_argument('--menu',action='store_true');a=p.parse_args()
    torch.set_num_threads(a.threads)
    assert digest(HERE/'paired_goals'/'receipt.json')==P['receipt_sha256']
    if a.budget=='high':CFG.update(num_samples=48,topk=12)
    cfg=dict(checkpoint_sha256=CFG['checkpoint_sha256'],frameskip=5,commit=CFG['source_commits'][a.backend])
    wm,pre,_,meta=load_native(a.source,a.checkpoint,HERE/'recovered_training_config.yaml',cfg,a.device,a.backend)
    orig={k:v.detach().cpu().clone() for k,v in wm.state_dict().items()}
    dest=a.out/a.budget;dest.mkdir(parents=True,exist_ok=True)
    (dest/f"identity_{a.backend}_{'_'.join(a.arms)}.json").write_text(json.dumps(meta,indent=2)+'\n')
    for m in json.loads((HERE/'paired_goals'/'receipt.json').read_text()):
        seed,shape=m['seed'],m['shape']
        if not m['accepted'] or (a.budget=='high' and seed not in P['high_budget_seeds']):continue
        c,d=load_case(m);print('REFERENCE_VERIFIED',seed,flush=True)
        for branch in CFG['branches']:
            root=dest/str(seed)/branch
            if 'frozen' in a.arms and a.budget=='base' and not (root/'action_zero'/'result.json').exists():controls(pre,c,seed,shape,branch,root)
            for arm in a.arms:
                if (root/arm/'result.json').exists():continue
                wm.load_state_dict(orig);wm.eval()
                run_arm(wm,pre,a.backend,arm,c,seed,shape,branch,a.device,root/arm)
        if a.menu:
            wm.load_state_dict(orig);wm.eval()
            menu_score(wm,pre,c,d,a.device,a.out/'menu'/f'{seed}.json',m)
if __name__=='__main__':main()
