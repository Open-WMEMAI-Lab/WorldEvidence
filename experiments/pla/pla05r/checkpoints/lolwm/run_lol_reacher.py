"""Evaluate LoL-WM hierarchical guidance on an external damping suite. Compare guidance enabled and disabled across independent tasks and both damping levels using shared initial states and random seeds."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import argparse, hashlib, importlib.util, json, pathlib, subprocess, sys, time, types
import numpy as np
import torch
from gymnasium.spaces import Box
from omegaconf import OmegaConf
from hydra.utils import instantiate
from stable_worldmodel.wm.utils import load_pretrained
from stable_worldmodel.policy import WorldModelPolicy, PlanConfig
from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

R=pathlib.Path(__file__).resolve().parent
SOURCE=R/"source"
PREPLAY=R.parent/"preplay_reacher"
SUITE=PREPLAY/"data/reacher_2c_ood_2x_damping.json"
STATS=PREPLAY/"data/action_scalers_and_stats.json"
WRAPPER=PREPLAY/"upstream/preplaywm/ood_wrappers.py"
CKPT=R/"checkpoints/ReacherCPT/ReacherCPT.pt"
ARCHIVE_SHA256="57bcf47d41eb27c650ec6c27515354fbc3956133c7d5b8d81f6426bf8acf6ebf"
WEIGHTS_SHA256="422a42c77bc4c5567fe30fd1b7a39a9c9dc609b44ecdd7e67f47fcf9e85769ae"
CONFIG_SHA256="12f52632a252c1d8abd307260a09488d737461466940e7ee40dd9f07be4903f1"
EVAL_SHA256="aa5f7afdccbcb844c7989dca5147da72cb07c8fb90614cd35cff6ce815cfbafa"
def digest(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def state_hash(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def source_module(path, module_name="preplay_author_ood"):
    spec=importlib.util.spec_from_file_location(module_name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[module_name]=m
    spec.loader.exec_module(m);return m

def spt_source():
    spec=importlib.util.find_spec("stable_pretraining")
    return pathlib.Path(spec.origin).parent/"backbone/utils.py"

def publisher_vit(**kwargs):
    # Load the actual dependency factory source without unrelated Lightning/probe imports.
    return source_module(spt_source(),"spt_exact_backbone_utils").vit_hf(**kwargs)

class Scale:
    def __init__(self,s):
        self.mean_=np.asarray(s["action_mean"])
        self.scale_=np.asarray(s["action_scale"])
    def inverse_transform(self,x):return x*self.scale_+self.mean_

def normalized(rgb):
    x=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255.
    return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi

@torch.inference_mode()
def evaluate(case,task,damping,method,model,conf,scale,args):
    env=ReacherDMControlWrapper(task="hard")
    ood=source_module(WRAPPER).OODReacherWrapper(env)
    seed=603700+case
    try:
        goal=np.asarray(task["goal_qpos"])
        start=np.asarray(task["start_qpos"])
        velocity=np.asarray(task["start_qvel"])
        ood.reset(seed=seed,options={"state":np.r_[goal,np.zeros(2)]})
        goal_rgb=env.render().copy()
        ood.reset(seed=seed,options={"state":np.r_[start,velocity]})
        ood.configure_ood(arc_theta=None,damping_mult=damping)
        phy=env.env.physics
        assert np.array_equal(phy.data.qpos,start)
        assert np.array_equal(phy.data.qvel,velocity)
        actual_damping=phy.model.dof_damping.copy().tolist()
        assert int(env.action_repeat)==2
        params=OmegaConf.to_container(conf.solver,resolve=True)
        params.update(device="cpu",seed=seed,batch_size=1,
                      u_num_samples=args.candidates,u_n_steps=args.iterations,u_topk=max(2,args.candidates//4),
                      a_num_samples=args.candidates,a_n_steps=args.iterations,a_topk=max(2,args.candidates//4),
                      a_bounded_actions=True)
        if method=="low_level_only":params["max_high_level_replans"]=0
        solver=instantiate(params,model=model)
        policy=WorldModelPolicy(solver,PlanConfig(**conf.plan_config),process={"action":scale})
        shape=env.action_space.shape
        batch_space=Box(low=-1,high=1,shape=(1,*shape),dtype=np.float64)
        policy.set_env(types.SimpleNamespace(num_envs=1,action_space=batch_space,single_action_space=env.action_space))
        states=[start.tolist()]; actions=[]; times=[]
        frame=env.render().copy(); goal_img=normalized(goal_rgb)[None,None]
        images=[frame]; clipped=0
        for step in range(args.steps):
            if step%int(conf.plan_config.action_block)==0:
                obs_img=normalized(env.render())[None,None]
            t=time.monotonic()
            a=policy.get_action({"pixels":obs_img,"goal":goal_img})[0]
            times.append(time.monotonic()-t)
            if not np.all(np.isfinite(a)):raise RuntimeError("Non-finite planner action")
            clipped+=int(np.any(np.abs(a)>1+1e-6)); a=np.clip(a,-1,1)
            ood.step(a.astype(np.float64))
            states.append(phy.data.qpos.copy().tolist());actions.append(a.tolist())
            if (step+1) in {25,50,75,args.steps}:images.append(env.render().copy())
        errs=np.linalg.norm(wrap(np.asarray(states)-goal),axis=1)
        replans=list(solver._high_level_replan_count)
        return {"case":case,"condition_damping":damping,"planner":method,"model_seed":seed,
                "final_rad":float(errs[-1]),"minimum_rad":float(errs.min()),"terminal_0p15":bool(errs[-1]<=.15),
                "ever_0p15":bool(errs.min()<=.15),"native_high_level_replans":replans,
                "measured_dof_damping":actual_damping,
                "start_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest(),
                "goal_frame_sha256":hashlib.sha256(goal_rgb.tobytes()).hexdigest(),"clipped_action_count":clipped,
                "planning_wall_sec":float(sum(times)),"state_trace":states,"action_trace":actions}, images+[goal_rgb]
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--cases",type=int,default=2);p.add_argument("--steps",type=int,default=100);p.add_argument("--candidates",type=int,default=16);p.add_argument("--iterations",type=int,default=3);p.add_argument("--out",type=pathlib.Path,default=R/"results");args=p.parse_args()
    assert 1<=args.cases<=8 and args.steps%5==0 and args.steps>=5 and args.candidates>=8 and args.iterations>=1
    args.out.mkdir(exist_ok=True)
    assert not (args.out/"manifest.json").exists()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    suite=json.loads(SUITE.read_text()); assert suite["suite_name"]=="reacher_2c_ood_2x_damping"
    stats=json.loads(STATS.read_text()); scale=Scale(stats["reacher"])
    archive_hash=digest(R/"checkpoints.tar.gz")
    weight_hash=digest(CKPT)
    config_hash=digest(CKPT.parent/"config.json")
    eval_hash=digest(CKPT.parent/"evaluation.yaml")
    if (archive_hash,weight_hash,config_hash,eval_hash)!=(ARCHIVE_SHA256,WEIGHTS_SHA256,CONFIG_SHA256,EVAL_SHA256):
        raise ValueError("Source checkpoint or release configuration checksum mismatch.")
    conf=OmegaConf.load(CKPT.parent/"evaluation.yaml"); model=load_pretrained(CKPT,extra_args={"encoder._target_":"__main__.publisher_vit"}).to(dtype=torch.float32).eval().requires_grad_(False)
    model.high_level_goal_cost_mode=conf.high_level_goal_cost.mode;model.subgoal_cost_mode=conf.subgoal_cost.mode
    initial=state_hash(model)
    provenance={"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=SOURCE,text=True).strip(),
        "preplay_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=PREPLAY/"upstream",text=True).strip(),
        "checkpoint_hf_revision":"1e854918a4b6d0ebdf434dde78165e3c87e62ea8",
        "checkpoint_archive_sha256":archive_hash,"reacher_weight_sha256":weight_hash,
        "reacher_config_sha256":config_hash,"reacher_evaluation_config_sha256":eval_hash,"source_suite_sha256":digest(SUITE),
        "source_scaler_sha256":digest(STATS),"source_ood_wrapper_sha256":digest(WRAPPER),"spt_vit_factory_source_sha256":digest(spt_source()),"loaded_tensor_hash":initial,
        "loaded_parameters":sum(x.numel() for x in model.parameters()),"torch":str(torch.__version__),
        "protocol":{"cases":list(range(args.cases)),"steps":args.steps,"actions_per_decision":5,"simulator_control_repeats_per_command":2,
                    "low_candidates_each_round":args.candidates,"low_rounds":args.iterations,
                    "high_candidates_each_round":args.candidates,"high_rounds":args.iterations,
                    "comparison":"Equal low-level search and action budget; hierarchy additionally uses macro search. No equal-compute claim.",
                    "scope":"External PreplayWM source suite, native author LoL solver and checkpoint, budget-limited CPU, wrapper hard task to match source suite, no original benchmark or hardware claim."}}
    (args.out/"manifest.json").write_text(json.dumps(provenance,indent=2))
    print(json.dumps(provenance),flush=True)
    episodes=[];frames={}
    for case,task in enumerate(suite["tasks"][:args.cases]):
        assert task["damping_mult"]==2 and task["stop_center"] is None
        for damping in [1.,2.]:
            for method in ["native_hierarchy","low_level_only"]:
                row,ims=evaluate(case,task,damping,method,model,conf,scale,args);episodes.append(row)
                frames[f"{case}_{damping}_{method}"]=np.stack(ims)
                print({k:v for k,v in row.items() if not k.endswith("_trace")},flush=True)
                (args.out/"episodes.json").write_text(json.dumps(episodes,indent=2))
                np.savez_compressed(args.out/"frames.npz",**frames)
    post=state_hash(model);assert post==initial
    for case in range(args.cases):
        rows=[r for r in episodes if r["case"]==case]
        assert len(rows)==4
        for key in ("start_frame_sha256","goal_frame_sha256","model_seed"):
            assert len({r[key] for r in rows})==1, (case,key)
        assert np.array_equal(rows[0]["measured_dof_damping"],rows[1]["measured_dof_damping"])
        assert np.array_equal(rows[2]["measured_dof_damping"],rows[3]["measured_dof_damping"])
        assert np.allclose(2*np.asarray(rows[0]["measured_dof_damping"]),rows[2]["measured_dof_damping"])
        assert all(bool(sum(r["native_high_level_replans"]))==(r["planner"]=="native_hierarchy") for r in rows)
    result={"completed_episodes":len(episodes),"frozen_tensor_hash_match":post==initial,
            "metrics":{}}
    for damping in [1.,2.]:
        for method in ["native_hierarchy","low_level_only"]:
            rs=[r for r in episodes if r["condition_damping"]==damping and r["planner"]==method]
            result["metrics"][f"{damping}x_{method}"]={"mean_final_rad":float(np.mean([r["final_rad"] for r in rs])),
              "mean_minimum_rad":float(np.mean([r["minimum_rad"] for r in rs])),
              "ever_0p15":int(sum(r["ever_0p15"] for r in rs)),"terminal_0p15":int(sum(r["terminal_0p15"] for r in rs)),
              "high_level_replans":int(sum(sum(r["native_high_level_replans"]) for r in rs))}
    (args.out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
