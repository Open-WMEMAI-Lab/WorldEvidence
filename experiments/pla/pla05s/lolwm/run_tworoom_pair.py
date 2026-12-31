"""Evaluate LoL-WM hierarchical guidance on two prespecified compound-glass navigation tasks. Both arms share initial states and random seeds under this study's planning budget."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
import argparse, hashlib, importlib.util, json, pathlib, subprocess, sys, time, types, importlib.metadata
import numpy as np
import torch
from gymnasium.spaces import Box
from omegaconf import OmegaConf
from hydra.utils import instantiate
from stable_worldmodel.wm.utils import load_pretrained
from stable_worldmodel.policy import WorldModelPolicy, PlanConfig
from stable_worldmodel.envs.two_room.env import TwoRoomEnv

R=pathlib.Path(__file__).resolve().parent
SOURCE=R/"source"
PREPLAY=R.parent/"figure_q"/"preplay_reacher"
SUITE=R.parent/"figure_q"/"pla05q_audit/source/suites/tworoom_2d_compound_crossdoor_glass.json"
STATS=PREPLAY/"data/action_scalers_and_stats.json"
WRAPPER=R/"preplay_source/preplaywm/ood_wrappers.py"
CKPT=R/"checkpoints/TwoRoomCPT/TwoRoomCPT.pt"
ARCHIVE_SHA256="57bcf47d41eb27c650ec6c27515354fbc3956133c7d5b8d81f6426bf8acf6ebf"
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
def evaluate(case,task,condition,method,model,conf,scale,args):
    # API compatibility only: publisher wrapper mutates agent_pos; native LoL
    # TwoRoom uses agent_position. Alias writable NumPy view of actual tensor.
    class CompatTwoRoom(TwoRoomEnv):
        @property
        def agent_pos(self): return self.agent_position.numpy()
    env=CompatTwoRoom()
    ood=source_module(WRAPPER).OODTwoRoomWrapper(env)
    seed=603700+case
    try:
        goal=np.asarray(task["goal"],dtype=np.float32)
        start=np.asarray(task["start"],dtype=np.float32)
        center=task["obstacle"]["center"]; hw=task["obstacle"]["half_w"]; hh=task["obstacle"]["half_h"]
        box=[center[0]-hw,center[1]-hh,center[0]+hw,center[1]+hh]
        ood.reset(seed=seed,options={"state":goal,"target_state":goal,"variation":[]})
        goal_rgb=env.render().copy()
        ood.reset(seed=seed,options={"state":start,"target_state":goal,"variation":[]})
        ood.configure_ood(bar_box=box,visible=False)
        assert np.array_equal(env.agent_pos,start)
        assert env.wall_pos==task["wall_x"] and float(env.door_positions[0])==task["door_y"] and env.wall_axis==1
        # Mechanism probe on an isolated position: exact wrapper rollback and rendered-state reset.
        p=np.array([center[0],center[1]+hh+7],dtype=np.float32)
        env._set_state(p)
        before=env.render().copy()
        ood.step(np.array([0.,-1.]))
        assert ood.ood_hits==1 and np.array_equal(env.agent_pos,p) and np.array_equal(env.render(),before)
        ood.reset(seed=seed,options={"state":start,"target_state":goal,"variation":[]})
        ood.configure_ood(bar_box=box,visible=False)
        assert np.array_equal(env.agent_pos,start) and ood.ood_hits==0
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
        states=[start.tolist()]; actions=[]; times=[]; contact_flags=[]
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
            prev_hits=ood.ood_hits
            ood.step(a.astype(np.float64))
            hit=ood.ood_hits>prev_hits
            if hit: assert np.array_equal(env.agent_pos,np.asarray(states[-1],dtype=np.float32))
            contact_flags.append(hit)
            states.append(env.agent_pos.copy().tolist());actions.append(a.tolist())
            if (step+1) in {25,50,75,args.steps}:images.append(env.render().copy())
        errs=np.linalg.norm(np.asarray(states)-goal,axis=1)
        replans=list(solver._high_level_replan_count)
        return {"case":case,"condition":condition,"planner":method,"model_seed":seed,
                "final_px":float(errs[-1]),"minimum_px":float(errs.min()),"terminal_16px":bool(errs[-1]<16.0),
                "ever_16px":bool(errs.min()<16.0),"native_high_level_replans":replans,
                "obstacle_box":box,"obstacle_hits":ood.ood_hits,"wall_x":env.wall_pos,"door_y":float(env.door_positions[0]),"rollback_probe":True,
                "start_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest(),
                "goal_frame_sha256":hashlib.sha256(goal_rgb.tobytes()).hexdigest(),"clipped_action_count":clipped,
                "planning_wall_sec":float(sum(times)),"state_trace":states,"action_trace":actions,"contact_flags":contact_flags}, images+[goal_rgb]
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--cases",type=int,default=2);p.add_argument("--steps",type=int,default=100);p.add_argument("--candidates",type=int,default=8);p.add_argument("--iterations",type=int,default=1);p.add_argument("--out",type=pathlib.Path,default=R/"results");args=p.parse_args()
    assert (args.cases,args.steps,args.candidates,args.iterations)==(2,100,8,1)
    args.out.mkdir(exist_ok=True)
    assert not (args.out/"manifest.json").exists()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    suite=json.loads(SUITE.read_text()); assert suite["suite"]=="tworoom_2d_compound_crossdoor_glass"
    stats=json.loads(STATS.read_text()); scale=Scale(stats["tworoom"])
    archive_hash=digest(R/("verified_archive.tar.gz" if (R/"verified_archive.tar.gz").is_file() else "checkpoints.tar.gz"))
    weight_hash=digest(CKPT)
    config_hash=digest(CKPT.parent/"config.json")
    eval_hash=digest(CKPT.parent/"evaluation.yaml")
    if (archive_hash,weight_hash,config_hash,eval_hash)!=(ARCHIVE_SHA256,"2b35caef83873a4bef18fa4b430e0b531f5ff025423e85f077f14b7d3ab08dde","12f52632a252c1d8abd307260a09488d737461466940e7ee40dd9f07be4903f1","57c8ce68156774cd594689417eca7b46f7ec72f6ed43a37e1db389497029e13d"):
        raise ValueError("Source checkpoint or release configuration checksum mismatch.")
    conf=OmegaConf.load(CKPT.parent/"evaluation.yaml"); model=load_pretrained(CKPT,extra_args={"encoder._target_":"__main__.publisher_vit"}).to(dtype=torch.float32).eval().requires_grad_(False)
    model.high_level_goal_cost_mode=conf.high_level_goal_cost.mode;model.subgoal_cost_mode=conf.subgoal_cost.mode
    initial=state_hash(model)
    provenance={"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=SOURCE,text=True).strip(),
        "preplay_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=R/"preplay_source",text=True).strip(),
        "checkpoint_hf_revision":"1e854918a4b6d0ebdf434dde78165e3c87e62ea8",
        "checkpoint_archive_sha256":archive_hash,"tworoom_weight_sha256":weight_hash,
        "tworoom_config_sha256":config_hash,"tworoom_evaluation_config_sha256":eval_hash,"source_suite_sha256":digest(SUITE),
        "source_scaler_sha256":digest(STATS),"source_ood_wrapper_sha256":digest(WRAPPER),"spt_vit_factory_source_sha256":digest(spt_source()),"loaded_tensor_hash":initial,
        "loaded_parameters":sum(x.numel() for x in model.parameters()),"torch":str(torch.__version__),"dependencies":{x:importlib.metadata.version(x) for x in ("transformers","stable-pretraining","gymnasium","hydra-core")},
        "protocol":{"conditions":["compound_glass"],"cases":list(range(args.cases)),"steps":args.steps,"actions_per_decision":5,"simulator_control_repeats_per_command":1,
                    "low_candidates_each_round":args.candidates,"low_rounds":args.iterations,
                    "high_candidates_each_round":args.candidates,"high_rounds":args.iterations,
                    "comparison":"Equal low-level search and action budget; hierarchy additionally uses macro search. No equal-compute claim.",
                    "scope":"External PreplayWM source suite, native author LoL solver and checkpoint, budget-limited CPU, author obstacle wrapper with state-field alias only, no original benchmark or hardware claim."}}
    (args.out/"manifest.json").write_text(json.dumps(provenance,indent=2))
    print(json.dumps(provenance),flush=True)
    episodes=[];frames={}
    for case,task in enumerate(suite["tasks"][:args.cases]):
        assert task["obstacle"]["kind"]=="glass"
        for condition in ["compound_glass"]:
            for method in ["native_hierarchy","low_level_only"]:
                row,ims=evaluate(case,task,condition,method,model,conf,scale,args);episodes.append(row)
                frames[f"{case}_{condition}_{method}"]=np.stack(ims)
                print({k:v for k,v in row.items() if not k.endswith("_trace")},flush=True)
                (args.out/"episodes.json").write_text(json.dumps(episodes,indent=2))
                np.savez_compressed(args.out/"frames.npz",**frames)
    post=state_hash(model);assert post==initial
    for case in range(args.cases):
        rows=[r for r in episodes if r["case"]==case]
        assert len(rows)==2
        for key in ("start_frame_sha256","goal_frame_sha256","model_seed"):
            assert len({r[key] for r in rows})==1, (case,key)
        assert rows[0]["obstacle_box"]==rows[1]["obstacle_box"]
        assert all(r["rollback_probe"] for r in rows)
        assert all(bool(sum(r["native_high_level_replans"]))==(r["planner"]=="native_hierarchy") for r in rows)
    result={"completed_episodes":len(episodes),"frozen_tensor_hash_match":post==initial,
            "metrics":{}}
    for condition in ["compound_glass"]:
        for method in ["native_hierarchy","low_level_only"]:
            rs=[r for r in episodes if r["condition"]==condition and r["planner"]==method]
            result["metrics"][f"{condition}_{method}"]={"mean_final_px":float(np.mean([r["final_px"] for r in rs])),
              "mean_minimum_px":float(np.mean([r["minimum_px"] for r in rs])),
              "ever_16px":int(sum(r["ever_16px"] for r in rs)),"terminal_16px":int(sum(r["terminal_16px"] for r in rs)),
              "high_level_replans":int(sum(sum(r["native_high_level_replans"]) for r in rs))}
    (args.out/"summary.json").write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
