"""Evaluate native planners under independently scheduled simulator interventions using object-centric metrics. Adaptation excludes target labels."""
from __future__ import annotations
import argparse,csv,json,hashlib,os,random,time,sys,platform
from pathlib import Path
import numpy as np
os.environ.setdefault("SDL_VIDEODRIVER","dummy")
os.environ.setdefault("SDL_AUDIODRIVER","dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT","1")
from previous_native_loader import load_native,digest
HERE=Path(__file__).parent
CFG=json.loads((HERE/"protocol.json").read_text())
def angle(a,b):return abs((float(a)-float(b)+np.pi)%(2*np.pi)-np.pi)
def objerr(a,b):return float(np.linalg.norm(a[2:4]-b[2:4]))
def objsuccess(a,b):return bool(objerr(a,b)<20 and angle(a[4],b[4])<np.pi/9)
def native_success(a,b):return bool(np.linalg.norm(a[:4]-b[:4])<20 and angle(a[4],b[4])<np.pi/9)
def schedule(t,branch):
    return "B" if branch=="reversal" and CFG["mechanism_switch_raw_steps"][0]<=t<CFG["mechanism_switch_raw_steps"][1] else "A"
def env_class():
    from env.pusht.pusht_env import PushTEnv
    class PhysicalEnv(PushTEnv):
        def __init__(self,shape,branch):
            super().__init__(with_velocity=True,with_target=True,shape=shape,damping=CFG["mechanisms"]["A"]["damping"])
            self.branch=branch;self.receipts=[]
        def apply(self,mechanism):
            m=CFG["mechanisms"][mechanism]
            for shp in self.agent.shapes:shp.friction=1.0
            for shp in self.block.shapes:shp.friction=m["friction"]
            self.space.damping=m["damping"]
        def prepare(self,seed,init_state):
            self.seed(int(seed));self.reset_to_state=init_state.copy()
            obs,state=self.reset();self.mass0=self.block.mass;self.moment0=self.block.moment
            self.apply("A")
            return obs,state
        def rollout(self,seed,init_state,actions):
            obs,state=self.prepare(seed,init_state)
            v=[obs["visual"]];p=[obs["proprio"]];s=[state];contacts=[];phys=[]
            for t,a in enumerate(actions):
                current=schedule(t,self.branch);self.apply(current)
                obs,r,d,info=self.step(a)
                v.append(obs["visual"]);p.append(obs["proprio"]);s.append(info["state"])
                contacts.append(int(info["n_contacts"]));phys.append([float(self.block.mass),float(self.block.moment),float(self.space.damping),float(next(iter(self.block.shapes)).friction)])
            result={"visual":np.stack(v),"proprio":np.stack(p)};states=np.stack(s)
            self.receipts.append({"states":states,"actions":np.asarray(actions).copy(),"contacts":np.asarray(contacts),"physics":np.asarray(phys),"stride_visual":result["visual"][::CFG["frameskip"]],"stride_proprio":result["proprio"][::CFG["frameskip"]]})
            return result,states
        def eval_state(self,goal_state,cur_state):
            return {"success":native_success(cur_state,goal_state),"state_dist":float(np.linalg.norm(goal_state-cur_state)),"object_error_px":objerr(cur_state,goal_state),"object_success":float(objsuccess(cur_state,goal_state))}
    return PhysicalEnv
def case(seed,shape):
    assert digest(HERE/'targets.json')==CFG['targets_sha256']
    target=next(z for z in json.loads((HERE/'targets.json').read_text()) if z['seed']==seed)
    assert target['shape']==shape
    init=np.r_[np.array(target['states'][0],np.float32),[0.,0.]]
    actions=np.asarray(target['actions_pixel_units'],np.float32)/100.
    E=env_class();stable=E(shape,"stable");reversal=E(shape,"reversal")
    try:
        o,s=stable.rollout(seed,init,actions);o2,s2=reversal.rollout(seed,init,actions)
        # No contact, goal displacement, or success filtering. Both branches share the stable reference goal.
        return {"init":s[0],"goal":s[-1],"obs0":{k:v[0:1][None] for k,v in o.items()},"obsg":{k:v[-1:][None] for k,v in o.items()},
                "reference_actions":actions,"reference_stable":s,"reference_reversal":s2,
                "reference_contacts_stable":stable.receipts[-1]["contacts"],"reference_contacts_reversal":reversal.receipts[-1]["contacts"],"attempt":0,
                "target":target}
    finally:stable.close();reversal.close()
class Logger:
    def __init__(self):self.entries=[]
    def log(self,d):self.entries.append(d)
def seed_all(s):
    import torch
    random.seed(s);np.random.seed(s%2**32);torch.manual_seed(s)
def run_arm(wm,pre,backend,arm,case_data,seed,shape,branch,device,out):
    import torch
    from env.serial_vector_env import SerialVectorEnv
    from planning.evaluator import PlanEvaluator
    from planning.objectives import create_objective_fn
    from omegaconf import OmegaConf
    E=env_class();e=E(shape,branch);ve=SerialVectorEnv([e])
    obs0,obsg=case_data["obs0"],case_data["obsg"]
    evaluator=PlanEvaluator(obs0,obsg,case_data["init"][None],case_data["goal"][None],ve,wm,CFG["frameskip"],[seed],pre,0,decode_for_viz=False)
    obj=create_objective_fn(1,2,"staged")
    if arm=="visual_only":obj=create_objective_fn(0,2,"staged")
    if arm=="proprio_only":
        # Native predicted proprioception and goal-proprio objective alone.
        # Retain the world model's visual input.
        def obj(pred,target,step=None):
            v=(pred["proprio"]-target["proprio"])**2
            v=v.mean(dim=tuple(range(2,v.ndim)))
            if step is None or step>=v.shape[1]-1:
                w=torch.tensor([2.**i for i in range(v.shape[1])],device=v.device);return (v*w/w.sum()).mean(1)
            return v[:,-1]
    sub=OmegaConf.create(dict(target="planning.cem.CEMPlanner",horizon=CFG["horizon"],topk=CFG["topk"],num_samples=CFG["num_samples"],var_scale=1,opt_steps=CFG["opt_steps"],eval_every=-1,**({"optimism_all_samples":True} if backend=="optta" else {})))
    logger=Logger();common=dict(max_iter=CFG["max_iter"],n_taken_actions=CFG["n_taken_actions"],sub_planner=sub,wm=wm,env=ve,action_dim=10,objective_fn=obj,preprocessor=pre,evaluator=evaluator,wandb_run=logger,log_filename=None,reuse_actions=True)
    if arm in ("frozen","proprio_only","visual_only"):
        from planning.mpc import MPCPlanner
        planner=MPCPlanner(**common)
    elif backend=="ada":
        from planning.adajepa_mpc import AdaJEPAMPCPlanner
        planner=AdaJEPAMPCPlanner(**common,adapt=CFG["adapt"])
    else:
        from planning.optta_mpc import OpTTAMPCPlanner
        planner=OpTTAMPCPlanner(**common,adapt={**CFG["adapt"],**CFG["optta"]})
        planner.run_seed=seed
    # both CEM noise streams use same first draw seed; later RNG independence checked rather than assumed.
    paired_seed=(seed*1_000_003)%2**31
    seed_all(paired_seed)
    if hasattr(planner.sub_planner,"reseed"):planner.sub_planner.reseed(paired_seed)
    start=time.perf_counter()
    try:
        act,lens=planner.plan(obs0,obsg)
        wall=time.perf_counter()-start
        # Official MPC evaluates cumulative action replays. The final receipt is the actual final trajectory.
        if len(e.receipts)!=planner.iter:raise AssertionError(("unexpected simulator calls",len(e.receipts),planner.iter))
        last=e.receipts[-1];s=last["states"];a=last["actions"]
        assert len(a)==planner.iter*CFG["n_taken_actions"]*CFG["frameskip"]
        # determinism of prefixes from repeated native evaluator calls, no hidden reset artefact across replan.
        for r in e.receipts:
            np.testing.assert_allclose(r["states"],s[:len(r["states"])],rtol=0,atol=1e-8)
            np.testing.assert_allclose(r["actions"],a[:len(r["actions"])],rtol=0,atol=1e-8)
        g=case_data["goal"]
        endpoints=np.arange(CFG["n_taken_actions"]*CFG["frameskip"],len(s),CFG["n_taken_actions"]*CFG["frameskip"])
        er=[objerr(s[t],g) for t in endpoints]
        rec={"source_episode":case_data["target"]["episode"],"source_segment":case_data["target"]["segment_index"],"source_offset":case_data["target"]["offset"],"seed":seed,"shape":shape,"branch":branch,"arm":arm,"backend":backend,"replans":int(planner.iter),"raw_actions":len(a),"final_object_error_px":objerr(s[-1],g),"initial_object_error_px":objerr(s[0],g),"final_object_angle_rad":angle(s[-1,4],g[4]),"native_success":native_success(s[-1],g),"object_success":objsuccess(s[-1],g),"contacts":int(last["contacts"].sum()),"wall_s":wall,"object_error_by_replan_px":er,"reference_reversal_error_px":objerr(case_data["reference_reversal"][-1],g),"reference_reversal_object_success":objsuccess(case_data["reference_reversal"][-1],g),"reference_stable_displacement_px":objerr(case_data["init"],g),"goal_generation_attempt":case_data["attempt"],"native_records":getattr(planner,"_records",[]),"logs":logger.entries}
        # independent action-only controls: apply seeded random actions (draw normalized standard Gaussian) and zeros.
        # Store the separately generated open-loop control trajectories.
        data={**last,"goal":g,"init":case_data["init"],"reference_stable":case_data["reference_stable"],"reference_reversal":case_data["reference_reversal"],"reference_actions":case_data["reference_actions"],"goal_visual":obsg["visual"],"reference_stable_contacts":case_data["reference_contacts_stable"],"reference_reversal_contacts":case_data["reference_contacts_reversal"]}
        out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"evidence.npz",**data)
        (out/"result.json").write_text(json.dumps(rec,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False)+"\n")
        print("COMPLETED",seed,shape,branch,arm,round(rec["final_object_error_px"],3),wall,flush=True)
    finally:e.close()
def controls(pre,c,seed,shape,branch,out):
    import torch
    E=env_class();results={}
    for name in ("action_random","action_zero"):
        e=E(shape,branch)
        try:
            rng=np.random.default_rng(seed+600)
            budget=CFG["max_iter"]*CFG["n_taken_actions"]*CFG["frameskip"];z=rng.normal(0,1,(budget,2)).astype(np.float32)
            actions=pre.denormalize_actions(torch.from_numpy(z)).numpy() if name=="action_random" else np.zeros((budget,2),np.float32)
            o,s=e.rollout(seed,c["init"],actions)
            r={"source_episode":c["target"]["episode"],"source_segment":c["target"]["segment_index"],"seed":seed,"shape":shape,"branch":branch,"arm":name,"raw_actions":budget,"final_object_error_px":objerr(s[-1],c["goal"]),"initial_object_error_px":objerr(s[0],c["goal"]),"final_object_angle_rad":angle(s[-1,4],c["goal"][4]),"native_success":native_success(s[-1],c["goal"]),"object_success":objsuccess(s[-1],c["goal"]),"contacts":int(e.receipts[-1]["contacts"].sum())}
            dest=out/name;dest.mkdir(parents=True,exist_ok=True);(dest/"result.json").write_text(json.dumps(r,indent=2)+"\n");np.savez_compressed(dest/"evidence.npz",**e.receipts[-1],goal=c["goal"],init=c["init"])
        finally:e.close()
def main():
    import torch
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--backend",choices=["ada","optta"],required=True);p.add_argument("--split",choices=["dev","test"],required=True);p.add_argument("--arms",nargs="+");p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4);p.add_argument("--out",type=Path,default=HERE/"results");p.add_argument("--seed-limit",type=int,default=None);p.add_argument("--part",type=int,default=0);p.add_argument("--parts",type=int,default=1);p.add_argument("--gpu-budget",action="store_true");a=p.parse_args()
    if a.gpu_budget:
        CFG.update(CFG["gpu_budget"]);CFG["optta"]["optimism_elites"]=CFG["num_samples"];CFG["optta"]["optimism_rho_schedule_steps"]=CFG["max_iter"]
    torch.set_num_threads(a.threads)
    cfg={"checkpoint_sha256":CFG["checkpoint_sha256"],"frameskip":5,"commit":CFG["source_commits"][a.backend]}
    wm,pre,_,meta=load_native(a.source,a.checkpoint,HERE/"recovered_training_config.yaml",cfg,a.device,a.backend)
    # Freeze copy of entire model state; restore before each arm/case, including any encoder parameters.
    orig={k:v.detach().cpu().clone() for k,v in wm.state_dict().items()}
    arms=a.arms or [k for k,v in CFG["arms"].items() if v==a.backend]
    assert all(CFG["arms"][k]==a.backend for k in arms)
    dest=a.out/a.split;dest.mkdir(parents=True,exist_ok=True);(dest/f"model_{a.backend}_{a.part}.json").write_text(json.dumps(meta,indent=2)+"\n")
    seeds=CFG["dev_seeds"] if a.split=="dev" else CFG["gpu_test_seeds"] if a.gpu_budget else CFG["test_seeds"]
    for i,seed in enumerate(seeds[:a.seed_limit]):
        if i%a.parts!=a.part:continue
        shape=next(z["shape"] for z in json.loads((HERE/"targets.json").read_text()) if z["seed"]==seed)
        c=case(seed,shape)
        for branch in CFG["branches"]:
            root=dest/str(seed)/branch
            if a.backend=="ada" and "frozen" in arms and not (root/"action_zero"/"result.json").exists():controls(pre,c,seed,shape,branch,root)
            for arm in arms:
                out=root/arm
                if (out/"result.json").exists():continue
                wm.load_state_dict(orig);wm.eval()
                run_arm(wm,pre,a.backend,arm,c,seed,shape,branch,a.device,out)
if __name__=="__main__":main()
