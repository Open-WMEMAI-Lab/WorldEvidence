"""Evaluate pinned AdaJEPA modules on native PushObj trajectories for the PLA-03 correspondence study."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, platform, pickletools, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
os.environ.setdefault("SDL_VIDEODRIVER","dummy")
os.environ.setdefault("SDL_AUDIODRIVER","dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT","1")

def digest(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def load_native(source,checkpoint,config,cfg,device,backend="ada"):
    # User-owned historical checkpoint with exact previously recorded hash. Full-module
    # checkpoint is a pickle, not a safe tensor file. Only load the verified trusted artifact.
    sha=digest(checkpoint)
    if sha!=cfg["checkpoint_sha256"]:raise ValueError("checkpoint digest mismatch")
    commit=subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()
    if commit!=cfg["commit"]:raise ValueError("upstream commit mismatch")
    if subprocess.check_output(["git","-C",str(source),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise ValueError("tracked upstream source modified")
    sys.path.insert(0,str((source if backend=="ada" else source/"temporal_straightening/code").resolve()))
    import torch
    import yaml
    from models.visual_world_model import VWorldModel
    if backend=="ada":
        from planning.adajepa import AdaJEPATrainer
    else:
        from planning.optta import OpTTATrainer as AdaJEPATrainer
    from preprocessor import Preprocessor
    from datasets.img_transforms import default_transform
    # Audit serialized global names without executing pickle; still not a security proof.
    with zipfile.ZipFile(checkpoint) as z:
        entries=[n for n in z.namelist() if n.endswith("/data.pkl")]
        if len(entries)!=1:raise ValueError("unexpected checkpoint container")
        globals_=sorted({arg for op,arg,_ in pickletools.genops(z.read(entries[0])) if op.name=="GLOBAL"})
    allowed=("models.encoder.resnet ","models.proprio ","models.vit ","models.vqvae ","torch ","torch._utils ","torch.nn.modules.","collections OrderedDict","__builtin__ getattr","__builtin__ set")
    if any(not any(k.startswith(p) for p in allowed) for k in globals_):raise ValueError("unreviewed pickle globals")
    train=yaml.safe_load(config.read_text())
    if train["frameskip"]!=cfg["frameskip"] or train["num_hist"]!=3:raise ValueError("checkpoint config mismatch")
    payload=torch.load(checkpoint,map_location=device,weights_only=False)
    model_kwargs={k:v for k,v in train["model"].items() if not k.startswith("_")}
    wm=VWorldModel(**model_kwargs,encoder=payload["encoder"],proprio_encoder=payload["proprio_encoder"],
        action_encoder=payload["action_encoder"],predictor=payload["predictor"],decoder=payload.get("decoder"),
        proprio_dim=train["proprio_emb_dim"],action_dim=train["action_emb_dim"],concat_dim=train["concat_dim"],
        num_action_repeat=train["num_action_repeat"],num_proprio_repeat=train["num_proprio_repeat"]).to(device)
    wm.eval()
    # Upstream dataset statistics in datasets/pusht_dset.py and exact transform in datasets/img_transforms.py.
    pre=Preprocessor(action_mean=torch.tensor([-.0087,.0068]),action_std=torch.tensor([.2019,.2002]),
        state_mean=torch.tensor([236.6155,264.5674,255.1307,266.3721,1.9584,-2.93032027,2.54307914]),
        state_std=torch.tensor([101.1202,87.0112,52.7054,57.4971,1.7556,74.84556075,74.14009094]),
        proprio_mean=torch.tensor([236.6155,264.5674,-2.93032027,2.54307914]),
        proprio_std=torch.tensor([101.1202,87.0112,74.84556075,74.14009094]),transform=default_transform(224))
    # Verify native action encoder accepts stacked five raw 2d actions.
    assert wm.action_encoder.patch_embed.in_channels==cfg["frameskip"]*2
    meta={"commit":commit,"checkpoint_sha256":sha,"checkpoint_epoch":int(payload["epoch"]),
          "params":sum(p.numel() for p in wm.parameters()),"encoder":type(wm.encoder).__name__,
          "predictor":type(wm.predictor).__name__,"num_hist":wm.num_hist,"frameskip":train["frameskip"],
          "checkpoint_globals":globals_,"torch":torch.__version__,"device":str(device)}
    return wm,pre,AdaJEPATrainer,meta

def simulate(init,actions,physical,seed,shape):
    from env.pusht.pusht_env import PushTEnv
    env=PushTEnv(with_velocity=True,with_target=True,shape=shape,reset_to_state=init.copy(),damping=physical["damping"])
    try:
        env.seed(int(seed));obs,state=env.reset()
        # Scale inertia with the physical mass intervention.
        env.block.mass*=physical["mass_scale"];env.block.moment*=physical["mass_scale"]
        visuals=[obs["visual"]];props=[obs["proprio"]];states=[state];contacts=[]
        for a in actions:
            o,_,_,info=env.step(a)
            visuals.append(o["visual"]);props.append(o["proprio"]);states.append(info["state"]);contacts.append(info["n_contacts"])
        return {"visual":np.stack(visuals),"proprio":np.stack(props),"state":np.stack(states),
            "action":np.asarray(actions,dtype=np.float32),"contacts":np.asarray(contacts)}
    finally:env.close()

def context(cfg,rng):
    f=cfg["frameskip"];n=cfg["support_chunks"]*f;a=cfg["probe_raw_action_amplitude"];q=cfg["query_raw_action_amplitude"]
    # Randomized base pose, reset probes. Fixed direction toward contact; vary vertical offsets.
    seeds=rng.integers(1,2**31-1,4);cx,cy=rng.uniform(235,275,2);angle=rng.uniform(-.35,.35)
    def state(j):
        return np.array([cx-78,cy+j,cx,cy,angle,0.,0.])
    def support(j):
        # same number and norm of inputs; varied approach direction. No oracle outcomes used.
        acts=np.tile([a,0.],(n,1))
        acts[:,1]=j*a/120.
        return state(j),acts
    h=[]
    for j,k in [(-12,"A"),(12,"B")]:
        init,act=support(j);h.append(simulate(init,act,cfg["mechanisms"][k],seeds[len(h)],cfg["shape"]))
    # Query initial state distinct from support initial states; use same prefix for all candidate futures.
    init=state(0)
    prefix=np.tile([a,0.],(cfg["query_prefix_chunks"]*f,1))
    # Four candidate actions with identical raw action norms. Query magnitude held out from support.
    menu=np.asarray([[q,0.],[0.,q],[0.,-q],[-q,0.]])
    target=int(rng.integers(len(menu)))
    branches={}
    for k in ["R","D"]:
        cur_init,cur_act=support(22)
        cur=simulate(cur_init,cur_act,cfg["mechanisms"][k],seeds[2],cfg["shape"])
        queries=[simulate(init,np.vstack([prefix,np.tile(a_i,(f,1))]),cfg["mechanisms"][k],seeds[3],cfg["shape"]) for a_i in menu]
        for t in queries[1:]:
            # same physical initial state and observed prefix for every candidate within branch.
            if not np.array_equal(t["visual"][:len(prefix)+1],queries[0]["visual"][:len(prefix)+1]):raise AssertionError("candidate-prefix mismatch")
            np.testing.assert_allclose(t["state"][:len(prefix)+1],queries[0]["state"][:len(prefix)+1],atol=1e-8,rtol=0)
        branches[k]={"current":cur,"queries":queries,"target_index":target}
    return {"history":h,"branches":branches}

def prepare(pre,tr,cfg,device):
    import torch
    f=cfg["frameskip"];raw=tr["action"]
    if len(raw)%f:raise ValueError("action stride")
    obs={k:tr[k][None,::f] for k in ("visual","proprio")}
    obs=pre.transform_obs(obs)
    obs={k:v.float().to(device) for k,v in obs.items()}
    action=pre.normalize_actions(torch.tensor(raw)[None]).reshape(1,-1,f*2).float().to(device)
    assert obs["visual"].shape[1]==action.shape[1]+1
    return obs,action

def adapted(trainer,arm,h,cur,cross):
    if arm=="frozen":return []
    if arm in ("current","default_encoder_current"):return trainer.finetune([cur[0]],[cur[1]],merge=False)
    if arm in ("history_replay","crossed_history"):
        h2=h if arm=="history_replay" else cross
        seg=h2+[cur]
        return trainer.finetune([x[0] for x in seg],[x[1] for x in seg],merge=False)
    if arm=="persistent_weights":
        return [loss for o,a in h+[cur] for loss in trainer.finetune([o],[a],merge=False)]
    if arm=="three_step_current":
        return [loss for _ in range(3) for loss in trainer.finetune([cur[0]],[cur[1]],merge=False)]
    raise ValueError(arm)

def metrics(wm,queries,prepared,target,device,frozen_targets=None):
    import torch
    with torch.no_grad():
        ods=[p[0] for p in prepared];acts=torch.cat([p[1] for p in prepared])
        obs={k:torch.cat([o[k][:,:-1] for o in ods]) for k in ods[0]}
        target_obs={k:torch.cat([o[k][:,-1:] for o in ods]) for k in ods[0]}
        # Actual model's autoregressive interface: three observed frames and three aligned
        # action chunks, last output is prediction of held-out frame.
        pred,_=wm.rollout(obs,acts)
        truth=wm.encode_obs(target_obs)
        pv=pred["visual"][:,-1:];pp=pred["proprio"][:,-1:]
        # Combined latent MSE: concatenate visual/proprio exactly as official concat_dim=1.
        pp=pp.unsqueeze(2).expand(-1,-1,pv.shape[2],-1)
        tv=truth["visual"];tp=truth["proprio"].unsqueeze(2).expand(-1,-1,tv.shape[2],-1)
        P=torch.cat([pv,pp],dim=-1).flatten(1)
        T=torch.cat([tv,tp],dim=-1).flatten(1)
        cost=((P[:,None,:]-T[None,:,:])**2).mean(-1)
        chosen=int(cost[:,target].argmin())
        top1=float((cost.argmin(1)==torch.arange(len(queries),device=device)).float().mean())
        mse=float(cost.diag().mean())
        # True block pose cost (not agent pose): normalized position error plus wrapped angle.
        states=np.stack([r["state"][-1] for r in queries]);g=states[target]
        angle=(states[:,4]-g[4]+np.pi)%(2*np.pi)-np.pi
        physical_cost=((states[:,2:4]-g[2:4])**2).sum(1)/512**2+angle**2/np.pi**2
        raw_span=np.max(np.linalg.norm(states[:,None,2:4]-states[None,:,2:4],axis=-1))
        fixed_mse=None
        if frozen_targets is not None:
            fixed_mse=float(((P-frozen_targets)**2).mean())
    return {"latent_mse_current_encoder":mse,"latent_mse_fixed_reference":fixed_mse,"top1_retrieval":top1,
        "decision_regret":float(physical_cost[chosen]-physical_cost.min()),"selected":chosen,"target":target,
        "endpoint_block_span_px":float(raw_span),"contacts":int(sum(r["contacts"].sum() for r in queries)),
        "latent_target":T.detach().cpu(),"prediction":P.detach().cpu()}

def run(source,checkpoint,train_cfg,cfg,split,out,device,threads):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(cfg["seeds"][split]);np.random.seed(cfg["seeds"][split])
    wm,pre,Trainer,meta=load_native(source,checkpoint,train_cfg,cfg,device)
    # One native trainer snapshot at full default parameter scope and one predictor-only.
    opts=cfg["adaptation"]
    trainer=Trainer(wm=wm,finetune_encoder=False,**opts)
    full=Trainer(wm=wm,finetune_encoder=True,**opts)
    n=1 if split=="smoke" else cfg["contexts"][split];rng=np.random.default_rng(cfg["seeds"][split])
    data=[context(cfg,rng) for _ in range(n)]
    out.mkdir(parents=True,exist_ok=True);rows=[];raw={}
    for i,c in enumerate(data):
        h=[prepare(pre,t,cfg,device) for t in c["history"]]
        # Crossed action correspondence: history observations remain; swap the two entire action sequences.
        # This preserves the exact action/observation marginals and count.
        cross=[(h[0][0],h[1][1]),(h[1][0],h[0][1])]
        # Native checkpoint stays fixed across contexts and arms.
        for k,b in c["branches"].items():
            cur=prepare(pre,b["current"],cfg,device);qp=[prepare(pre,q,cfg,device) for q in b["queries"]]
            full.reset();wm.eval()
            baseline=metrics(wm,b["queries"],qp,b["target_index"],device)
            frozen_target=baseline["latent_target"].to(device)
            raw[f"c{i}_{k}_states"]=np.stack([q["state"] for q in b["queries"]])
            raw[f"c{i}_{k}_actions"]=np.stack([q["action"] for q in b["queries"]])
            raw[f"c{i}_{k}_frames"]=np.stack([q["visual"][::cfg["frameskip"]] for q in b["queries"]])
            raw[f"c{i}_{k}_proprio"]=np.stack([q["proprio"][::cfg["frameskip"]] for q in b["queries"]])
            raw[f"c{i}_{k}_current_frames"]=b["current"]["visual"][::cfg["frameskip"]]
            raw[f"c{i}_{k}_current_actions"]=b["current"]["action"]
            raw[f"c{i}_{k}_current_proprio"]=b["current"]["proprio"][::cfg["frameskip"]]
            for arm in cfg["arms"]:
                full.reset();wm.eval();t0=time.perf_counter()
                # Seeds shared for paired arm randomness. Native trainer's exact default
                # finetune_encoder=True evaluated only by physical decision and own latent loss.
                torch.manual_seed(cfg["seeds"][split]+i)
                tr=full if arm=="default_encoder_current" else trainer
                losses=adapted(tr,arm,h,cur,cross)
                if not np.isfinite(losses).all():raise ValueError("nonfinite training loss")
                wm.eval()
                m=metrics(wm,b["queries"],qp,b["target_index"],device,
                          frozen_targets=None if arm=="default_encoder_current" else frozen_target)
                raw[f"c{i}_{k}_{arm}_pred"]=m.pop("prediction").numpy()
                raw[f"c{i}_{k}_{arm}_target"]=m.pop("latent_target").numpy()
                if arm!="default_encoder_current":
                    # Encoder-fixed cost must equal the separately evaluated fixed-reference MSE.
                    if abs(m["latent_mse_current_encoder"]-m["latent_mse_fixed_reference"])>1e-6:raise ValueError("fixed encoder drift")
                row={"context":i,"branch":k,"arm":arm,**m,"update_steps":len(losses),"update_losses":json.dumps(losses),"wall_s":time.perf_counter()-t0}
                rows.append(row)
                print("RESULT",split,i,k,arm,round(m["latent_mse_current_encoder"],6),round(m["decision_regret"],6),flush=True)
        for j,t in enumerate(c["history"]):
            raw[f"c{i}_hist{j}_frames"]=t["visual"][::cfg["frameskip"]]
            raw[f"c{i}_hist{j}_actions"]=t["action"]
            raw[f"c{i}_hist{j}_proprio"]=t["proprio"][::cfg["frameskip"]]
            raw[f"c{i}_hist{j}_states"]=t["state"]
    with (out/f"{split}_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(out/f"{split}_native_evidence.npz",**raw)
    (out/f"{split}_receipt.json").write_text(json.dumps({"model":meta,"split":split,"contexts":n,"arms":cfg["arms"],
        "python":platform.python_version(),"numpy":np.__version__,"cuda":torch.cuda.is_available(),"complete":True},indent=2)+"\n")

def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--train-config",type=Path,required=True)
    p.add_argument("--protocol",type=Path,default=Path(__file__).with_name("protocol.json"));p.add_argument("--split",choices=["smoke","dev","test"],default="smoke");p.add_argument("--out",type=Path,default=Path("results"));p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();run(a.source,a.checkpoint,a.train_config,json.loads(a.protocol.read_text()),a.split,a.out,a.device,a.threads)
if __name__=="__main__":main()
