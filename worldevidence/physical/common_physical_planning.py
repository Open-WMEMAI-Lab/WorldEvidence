"""Compare publisher checkpoints on a fixed DROID candidate menu for offline motion-plan retrieval.
Use separate publisher environments to avoid conflicting app/src packages."""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from worldevidence import physical_plan_protocol as protocol
from worldevidence import hjepa_droid_reference as hj
from worldevidence import robojepa_physical as robo

ROOT = Path("/tmp/worldevidence-common-physical")
OUT = Path("/kaggle/working/output/common-physical")
META = ROOT / "jepa-wms"
META_PIN = "13cf1d9c7e476f53c17714d2e0f1dc239a883ce0"
META_MODELS = ("jepa_wm_droid", "dino_wm_droid", "vjepa2_ac_droid")
REQUIRE, SHA, READ, WRITE = robo.require, robo.sha, robo.read, robo.write
H, Q, TIMES = protocol.HORIZON, protocol.QUERY, protocol.TIMES


def array_hash(x):
    x = np.ascontiguousarray(x)
    return hashlib.sha256(str((x.shape, x.dtype)).encode()+x.tobytes()).hexdigest()


def pin_source(path, url, pin):
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","clone",url,str(path)],check=True)
        subprocess.run(["git","-C",str(path),"checkout","--detach",pin],check=True)
    robo.verify_upstream(path,pin)
    return path


def fingerprint(module):
    """Fingerprint loaded parameters, not just downloaded files."""
    import torch
    h=hashlib.sha256()
    for name,p in sorted(module.named_parameters()):
        v=p.detach().cpu().contiguous()
        h.update(name.encode()+str((tuple(v.shape),v.dtype)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def prepare_meta():
    from huggingface_hub import HfApi, hf_hub_download
    pin_source(META,"https://github.com/facebookresearch/jepa-wms.git",META_PIN)
    dest=OUT/"meta-release.json"
    old=READ(dest) if dest.exists() else None
    info=HfApi().model_info("facebook/jepa-wms",revision=old["revision"] if old else None,files_metadata=True)
    entries={x.rfilename:x for x in info.siblings}
    files={}
    for name in META_MODELS:
        filename=name+".pth.tar"
        REQUIRE(filename in entries,"Missing native publisher checkpoint")
        entry=entries[filename]
        p=Path(hf_hub_download("facebook/jepa-wms",filename,revision=info.sha,local_dir=ROOT/"meta-weights"))
        REQUIRE(entry.lfs is not None and p.stat().st_size==entry.size and SHA(p)==entry.lfs.sha256,
                "Publisher LFS integrity mismatch")
        files[name]=dict(path=str(p),sha256=SHA(p))
    lock=dict(source=META_PIN,revision=info.sha,weights=files)
    REQUIRE(old is None or old==lock,"Meta release identity changed")
    WRITE(dest,lock)


def export_droid():
    # Publisher's exact public 16-episode DROID reference; no replacement clips.
    import torch
    os.environ["HJEPA_HOME"]=str(hj.ROOT)
    source=hj.source()
    source_lock=hj.validate_lock()
    sys.path.insert(0,str(source/"h_jepa"))
    from droid_data import DROIDClipReader
    clipfile=source/"h_jepa/droid_assets/droid_clips_waypoint_curated16v2_5fps_gw36.json"
    specs=READ(clipfile)
    REQUIRE(len(specs)==16 and all(x["fps"]==5 for x in specs),"Unexpected publisher clip cohort")
    ds=DROIDClipReader(data_path=None,camera_views=["left_mp4_path"],num_frames=specs[0]["num_frames"],
                       fps=5,frozen_clips=str(clipfile),deterministic_getitem=True)
    ids=[x["episode_path"] for x in specs]
    splits=protocol.split(ids)
    records={}
    (ROOT/"clips").mkdir(parents=True,exist_ok=True)
    for i,eid in enumerate(ids):
        obs,actions,states,_,_=ds[i]
        frames=obs["visual"][:Q+H+1].contiguous().numpy()
        a=actions[:Q+H].contiguous().numpy()
        st=states[:Q+H+1].contiguous().numpy()
        REQUIRE(frames.shape[:2]==(Q+H+1,3) and frames.dtype==np.uint8,"Wrong RGB clip")
        REQUIRE(a.shape==(Q+H,7) and st.shape==(Q+H+1,7) and np.isfinite(a).all() and np.isfinite(st).all(),
                "Wrong measured motion")
        np.testing.assert_allclose(a[:,:3],np.diff(st[:,:3],axis=0),atol=2e-6,rtol=1e-5)
        path=ROOT/"clips"/f"{i:02d}.npz"
        tmp=path.with_suffix(".partial.npz")
        np.savez_compressed(tmp,frames=frames,actions=a,states=st)
        os.replace(tmp,path)
        records[eid]=dict(file=path.name,sha256=SHA(path),raw_rgb=array_hash(frames),
                          actions=array_hash(a),states=array_hash(st),indices=specs[i]["indices"][:Q+H+1])
    lock=dict(dataset="DROID 1.0.1 / H-JEPA publisher eval16",source=hj.PIN,
              publisher_manifest=SHA(clipfile),publisher_release=source_lock["revisions"]["dataset"],
              fps=5,query=Q,horizon=H,records=records,split=splits)
    dest=OUT/"corpus.json"
    if dest.exists():
        # Compare numerical arrays independently of ZIP timestamps.
        prev=READ(dest)
        for e in records:
            REQUIRE(all(prev["records"][e][k]==records[e][k] for k in ("raw_rgb","actions","states","indices")),
                    "Source recording changed")
        REQUIRE(all(prev[k]==lock[k] for k in lock if k!="records"),"Corpus changed")
    WRITE(dest,lock)


def read_clip(corpus,eid):
    r=corpus["records"][eid]; p=ROOT/"clips"/r["file"]
    REQUIRE(SHA(p)==r["sha256"],"Physical recording changed")
    with np.load(p,allow_pickle=False) as f:
        q={k:f[k] for k in ("frames","actions","states")}
    for k,h in (("frames","raw_rgb"),("actions","actions"),("states","states")):
        REQUIRE(array_hash(q[k])==r[h],"Physical array changed")
    return q


def images(clip,eid,shift,*,query=None,horizon=None,times=None):
    """Same raw RGB before native preprocessing; final goal always uncorrupted."""
    import torch
    import torch.nn.functional as F
    Q0,H0,T0=(Q if query is None else query),(H if horizon is None else horizon),(TIMES if times is None else times)
    frames=clip["frames"]
    result={}
    for t in (0,*T0):
        k=Q0+t
        mode="clean" if t==H0 else shift
        index=max(0,k-2) if mode=="delay" else k
        x=torch.from_numpy(frames[index].copy()).float()/255
        if mode=="dim":x=x*.5
        elif mode=="noise":
            seed=int.from_bytes(hashlib.sha256(f"{eid}:{k}".encode()).digest()[:8],"little")
            g=torch.Generator().manual_seed(seed)
            x=(x+.05*torch.randn(x.shape,generator=g)).clamp(0,1)
        elif mode=="blur":
            x=F.avg_pool2d(F.pad(x[None],(3,3,3,3),mode="reflect"),7,stride=1)[0]
        elif mode=="occlusion":
            h,w=x.shape[-2:];x[:,h//4:3*h//4,w//4:3*w//4]=.5
        result[t]=(x*255).round().clamp(0,255).to(torch.uint8).contiguous()
    return result


def hjepa_model(name,*,horizon=None,times=None):
    H0,T0=(H if horizon is None else horizon),(TIMES if times is None else times)
    import torch
    from omegaconf import OmegaConf
    source=hj.source()
    os.environ["HJEPA_HOME"]=str(hj.ROOT)
    lock=hj.validate_lock()
    sys.path.insert(0,str(source/"h_jepa"))
    from planning_eval import load_model, _load_policy_normalizer_artifact
    from droid_eval import img_transform
    from hierarchical_solver import LevelCostModel
    kind="flat" if name=="lewm" else "l2"
    ckpt=hj.ROOT/"ckpts/droid"/f"droid_{name}"/"seed1"/f"droid_{name}_object.ckpt"
    cfg=OmegaConf.load(source/"h_jepa/config/eval"/f"droid_{kind}.yaml")
    cfg.policy=str(ckpt)
    model=load_model(cfg).eval().requires_grad_(False)
    stats=_load_policy_normalizer_artifact(cfg)["stats"]["action"]
    mean=torch.as_tensor(stats["mean"],device="cuda",dtype=torch.float32).reshape(7)
    std=torch.as_tensor(stats["std"],device="cuda",dtype=torch.float32).reshape(7)
    REQUIRE(bool((std>0).all()),"Native action normalization invalid")
    tf=img_transform(cfg.img_size)
    levels=[model] if kind=="flat" else [model.get_level(1),model.get_level(2)]
    if kind=="l2":
        REQUIRE(model.num_levels==2 and levels[1].temporal_stride==3 and levels[1].temporal_window_size==1,
                "Publisher hierarchy changed")
        projector=LevelCostModel(levels[0],levels[1:])
    @torch.inference_mode()
    def costs(frames, candidates, state):
        px={t:tf(x)[None,None].cuda() for t,x in frames.items()}
        lower=levels[0]
        enc={t:lower.encode({"pixels":v})["embed_0"] for t,v in px.items()}
        if kind=="l2":
            up=levels[1]
            goals={t:up.encode({"embed_1":v},key="embed_1",chunk_temporal_inputs=True)["embed_0"] for t,v in enc.items()}
        rows=[]
        for candidate in candidates:
            action=((torch.as_tensor(candidate,device="cuda",dtype=torch.float32)-mean)/std)[None,None]
            seq=lower.rollout({"pixels":px[0][:,None],"embed_0":enc[0][:,None]},action)["predicted_embed_0"]
            REQUIRE(seq.shape[:3]==(1,1,H0+1),"Native lower rollout mismatch")
            if kind=="l2":
                # Native published action pooling, followed by the actual upper predictor.
                # This fixed candidate evaluation is not the publisher top-down optimizer.
                macro=projector._encode_actions_up(seq,action,pad=0,dense=False)
                REQUIRE(macro.shape[:3]==(1,1,H0//3),"Native macro-action count mismatch")
                upper=up.rollout({"pixels":px[0][:,None],"embed_0":goals[0][:,None]},macro)["predicted_embed_0"]
                REQUIRE(upper.shape[:3]==(1,1,H0//3+1),"Native upper rollout mismatch")
                rows.append([float((upper[:,:,t//3]-goals[t]).square().sum()) for t in T0])
            else:
                rows.append([float((seq[:,:,t]-enc[t]).square().sum()) for t in T0])
        return rows
    return costs,dict(source=hj.PIN,checkpoint_sha256=SHA(ckpt),normalizer_sha256=SHA(ckpt.parent/"normalizer.pt"),
                      release=lock["revisions"]["model"],loaded_parameter_sha256=fingerprint(model),mode="native_flat" if kind=="flat" else "native_two_level_candidate_rollout")


def meta_model(name,*,horizon=None,times=None,evaluation_fps=5):
    H0,T0=(H if horizon is None else horizon),(TIMES if times is None else times)
    import torch
    robo.verify_upstream(META,META_PIN)
    os.environ.setdefault("JEPAWM_LOGS",str(ROOT/"meta-logs"))
    os.environ.setdefault("JEPAWM_CKPT",str(ROOT/"meta-weights"))
    lock=READ(OUT/"meta-release.json")
    REQUIRE(lock["source"]==META_PIN,"Meta source mismatch")
    entry=lock["weights"][name]
    REQUIRE(SHA(entry["path"])==entry["sha256"],"Checkpoint bytes changed")
    sys.path.insert(0,str(META))
    spec=importlib.util.spec_from_file_location("we_native_meta_hub",META/"hubconf.py")
    hub=importlib.util.module_from_spec(spec);spec.loader.exec_module(hub)
    # Redirect only the checkpoint locator to the verified HF blob; use publisher loader unchanged.
    hub._get_checkpoint_path=lambda model_name,**kw: entry["path"] if model_name==name else None
    model,pre=hub._load_model(name,pretrained=True,device="cuda:0")
    model.eval().requires_grad_(False)
    REQUIRE(model.action_dim==7 and model.tubelet_size_enc==1,"Unexpected native action space")
    from app.vjepa_wm.utils import clean_state_dict
    checkpoint=torch.load(entry["path"],map_location="cpu",weights_only=True)
    checked={}
    for key in ("predictor","action_encoder","proprio_encoder"):
        module=getattr(model.model,key,None)
        if module is None:continue
        params=dict(module.named_parameters())
        if not params:continue
        REQUIRE(key in checkpoint,"Missing learned native module "+key)
        weights=clean_state_dict(checkpoint[key])
        if key=="predictor":
            for suffix in ("weight","bias"):
                old="state_encoder."+suffix
                if old in weights:weights["proprio_encoder."+suffix]=weights.pop(old)
        REQUIRE(set(params)<=set(weights),"Unverified learned parameters in "+key)
        for k,v in params.items():
            REQUIRE(torch.equal(v.detach().cpu(),weights[k].to(v.dtype)),
                    "Checkpoint parameter mismatch: "+key+"."+k)
        checked[key]=len(params)
    REQUIRE("predictor" in checked,"No native predictor parameters verified")
    del checkpoint,weights
    live_sha=fingerprint(model)
    @torch.inference_mode()
    def costs(frames,candidates,state):
        goals={t:model.encode(im[None,None]) for t,im in frames.items()}
        rows=[]
        for candidate in candidates:
            # Publisher DROID evaluation plans raw pose deltas (normalize_action=false).
            action=torch.as_tensor(candidate,device="cuda",dtype=torch.float32)[:,None]
            z=model.unroll(goals[0],act_suffix=action)
            REQUIRE(z.shape[0]==H0+1 and z.shape[1]==1,"Native FAIR rollout mismatch")
            rows.append([float((z[t]-goals[t][:,0]).square().mean()) for t in T0])
        return rows
    return costs,dict(source=META_PIN,checkpoint_sha256=entry["sha256"],release=lock["revision"],loaded_parameter_sha256=live_sha,verified_parameter_counts=checked,
                      mode="native_fair_autoregression",trained_fps=4,evaluation_fps=evaluation_fps)


def robo_model(*,horizon=None,times=None,evaluation_fps=5):
    H0,T0=(H if horizon is None else horizon),(TIMES if times is None else times)
    import torch
    import torch.nn.functional as F
    source=robo.ROOT/"source"
    robo.verify_upstream(source)
    robo.verify_upstream(robo.ROOT/"vjepa2",robo.ENCODER_SOURCE)
    os.environ["VJEPA2_HUB_REPO"]=str(robo.ROOT/"vjepa2")
    sys.path.insert(0,str(source))
    from app.robo_jepa.world_model import WorldModel, compute_new_pose
    from app.robo_jepa.transforms import make_transforms
    from scripts.evals.eval_droid_holdout import EVAL_AUGS
    dest=ROOT/"robojepa-50m-final";dest.mkdir(parents=True,exist_ok=True)
    cfg=READ(source/"configs/released/wm-50m/config.json");cfg["attn_impl"]="sdpa"
    WRITE(dest/"config.json",cfg)
    url="https://dl.fbaipublicfiles.com/robojepa/wm/wm-50m/cooldown_50m_120k.pth.tar"
    ckpt=dest/"world_model.pth.tar"
    enc=robo.ROOT/"encoder.pth.tar"
    robo.fetch(url,ckpt)
    robo.fetch("https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt",enc)
    wm=WorldModel.load_pretrained(str(dest),encoder_path=str(enc),load_decoder=False,device="cuda")
    raw=torch.load(ckpt,map_location="cpu",weights_only=True)
    tensors={k.replace("module.",""):v for k,v in raw.get("predictor",raw.get("model")).items()}
    live=wm.transition_model.state_dict()
    REQUIRE(set(tensors)==set(live) and all(torch.equal(v.detach().cpu(),tensors[k].to(v.dtype)) for k,v in live.items()),
            "Native RoboJEPA predictor does not exactly match checkpoint")
    del raw,tensors,live
    wm.transition_model.eval().requires_grad_(False)
    wm.encoder.eval().requires_grad_(False)
    tf=make_transforms(**EVAL_AUGS)
    eid=torch.tensor([list(wm.model.embodiment_list).index("franka")],device="cuda")
    views=torch.tensor([[0]],device="cuda",dtype=torch.long)
    def pad(x):return F.pad(x,(0,64-x.shape[-1]))
    @torch.inference_mode()
    def encode(im):
        robo.seed_all(20261203)
        v,_=tf(im.permute(1,2,0)[None])
        x=wm.encoder(v[None].cuda().float())
        z=x.reshape(1,1,1,15,20,-1)
        return F.layer_norm(z,(z.shape[-1],)) if wm.encoder_layernorm else z
    @torch.inference_mode()
    def costs(frames,candidates,state):
        goals={t:encode(im) for t,im in frames.items()}
        rows=[]
        for candidate in candidates:
            actions=pad(torch.as_tensor(candidate,device="cuda",dtype=torch.float32)[None])
            pose=pad(torch.as_tensor(state,device="cuda",dtype=torch.float32)[None,None])
            hist=goals[0]
            poses=pose
            row=[]
            for t in range(1,H0+1):
                left=max(0,t-8)
                z,_,_,_=wm.forward(hist[:,left:],actions[:,left:t],poses[:,left:],
                                     None,view_map=views,embodiment_ids=eid,
                                     dt=torch.full((1,t-left),1/evaluation_fps,device="cuda"))
                y=z[:,-1:]
                REQUIRE(y.shape==hist[:,-1:].shape and bool(torch.isfinite(y).all()),"Invalid native RoboJEPA forecast")
                # Integrate candidate motion, never use the recorded future query pose.
                pose=pad(compute_new_pose(pose,actions[:,t-1:t],embodiment_ids=eid[:,None],
                                           embodiment_list=wm.model.embodiment_list))
                poses=torch.cat((poses,pose),dim=1)
                hist=torch.cat((hist,y),dim=1)
                if t in T0:row.append(float((y-goals[t]).abs().mean()))
            rows.append(row)
        return rows
    return costs,dict(source=robo.UPSTREAM,encoder_source=robo.ENCODER_SOURCE,checkpoint_sha256=SHA(ckpt),
                      encoder_sha256=SHA(enc),config_sha256=SHA(dest/"config.json"),url=url,
                      predictor_parameter_sha256=fingerprint(wm.transition_model),encoder_parameter_sha256=fingerprint(wm.encoder),
                      mode="native_robojepa_sliding_autoregression",trained_fps=1.25,evaluation_fps=evaluation_fps)


def model_loader(name):
    if name in ("lewm","hjepa_l2"):return hjepa_model(name)
    if name in META_MODELS:return meta_model(name)
    return robo_model()


def source_hashes():
    return {p.name:SHA(p) for p in (Path(__file__),Path(protocol.__file__),Path(hj.__file__),Path(robo.__file__))}


def run(name,max_new):
    import torch
    REQUIRE(torch.cuda.is_available(),"Native GPU required")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    corpus=READ(OUT/"corpus.json")
    REQUIRE(corpus["split"]==protocol.split(list(corpus["records"])),"Cohort changed")
    donors=corpus["split"]["donor"]
    candidates=np.stack([read_clip(corpus,d)["actions"][Q:Q+H] for d in donors])
    native_cost,lock=model_loader(name)
    contract=dict(model=name,model_lock=lock,corpus_sha256=SHA(OUT/"corpus.json"),sources=source_hashes(),
                  donor_ids=donors,candidates_sha256=array_hash(candidates),times=list(TIMES),
                  shifts=list(protocol.SHIFTS),schedules={a:list(s) for a,s in protocol.SCHEDULES.items()})
    path=OUT/name/"contract.json"
    if path.exists():REQUIRE(READ(path)==contract,"Native model or common contract changed")
    else:WRITE(path,contract)
    new=0
    for split in ("calibration","test"):
        for i,eid in enumerate(corpus["split"][split]):
            clip=read_clip(corpus,eid)
            for shift in protocol.SHIFTS:
                p=OUT/name/split/f"{i}-{shift}.json"
                if p.exists():
                    r=READ(p)
                    REQUIRE(r["contract"]==SHA(path) and r["episode"]==eid,"Existing native receipt changed")
                    continue
                frames=images(clip,eid,shift)
                # Only current proprioception is provided; future reference motion is not passed.
                cost=np.asarray(native_cost(frames,candidates,clip["states"][Q]),dtype=np.float64)
                REQUIRE(cost.shape==(8,len(TIMES)) and np.isfinite(cost).all() and (cost>=0).all(),"Invalid native cost")
                WRITE(p,dict(contract=SHA(path),episode=eid,shift=shift,
                             delivered={str(t):array_hash(im.numpy()) for t,im in frames.items()},cost=cost.tolist()))
                new+=1
                print(name,split,i,shift,flush=True)
                if max_new and new>=max_new:return


def audit():
    corpus=READ(OUT/"corpus.json")
    candidates=np.stack([read_clip(corpus,d)["actions"][Q:Q+H] for d in corpus["split"]["donor"]])
    common={};result={}
    for name in protocol.MODELS:
        path=OUT/name/"contract.json";c=READ(path)
        REQUIRE(c["model"]==name and c["corpus_sha256"]==SHA(OUT/"corpus.json") and c["sources"]==source_hashes(),
                "Wrong native experiment contract")
        REQUIRE(c["candidates_sha256"]==array_hash(candidates) and c["donor_ids"]==corpus["split"]["donor"] and
                c["times"]==list(TIMES) and c["shifts"]==list(protocol.SHIFTS) and
                c["schedules"]=={a:list(s) for a,s in protocol.SCHEDULES.items()},"Unmatched common protocol")
        result[name]={}
        for shift in protocol.SHIFTS:
            rows={}
            for split in ("calibration","test"):
                rows[split]=[]
                for i,eid in enumerate(corpus["split"][split]):
                    r=READ(OUT/name/split/f"{i}-{shift}.json")
                    REQUIRE(r["contract"]==SHA(path) and r["episode"]==eid and r["shift"]==shift,"Missing paired receipt")
                    key=(eid,shift)
                    if key in common:REQUIRE(common[key]==r["delivered"],"Different raw RGB between models")
                    else:common[key]=r["delivered"]
                    clip=read_clip(corpus,eid)
                    REQUIRE(r["delivered"]=={str(t):array_hash(im.numpy()) for t,im in images(clip,eid,shift).items()},
                            "Delivered images do not match the registered corruption")
                    truth=protocol.physical_cost(candidates,clip["actions"][Q:Q+H])
                    rows[split].append(protocol.evaluate(r["cost"],truth))
            result[name][shift]=dict(**rows,transfer=protocol.transfer(rows["calibration"],rows["test"]))
    WRITE(OUT/"audit.json",dict(status="paired_droid_offline_motion_plan_retrieval",results=result,
        limits="One physical corpus; six named released models; four calibration and four test episodes. Source donor motion selection, not actual execution of alternative plans. Retrospective waypoint disclosure, not prospective acquisition. Native temporal-rate shifts for FAIR and RoboJEPA; no unseen-embodiment, success, necessity or priority claim."))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(14,7),squeeze=False)
    for ax,name in zip(axs.flat,protocol.MODELS):
        for arm in protocol.SCHEDULES:
            ax.plot(protocol.SHIFTS,[100*np.mean([x[arm]["regret_m"] for x in result[name][s]["test"]]) for s in protocol.SHIFTS],marker="o",label=arm)
        ax.set_title(name);ax.tick_params(axis="x",rotation=35);ax.set_ylabel("Motion-menu regret (cm)")
    axs[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/"paired_motion_regret.svg");plt.close(fig)


def main():
    os.environ.setdefault("HF_HOME",str(ROOT/"hf-cache"))
    os.environ.setdefault("TORCH_HOME",str(ROOT/"torch-cache"))
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("export-droid","prepare-meta","run","audit"))
    p.add_argument("--model",choices=protocol.MODELS)
    p.add_argument("--max-new",type=int,default=0)
    a=p.parse_args()
    REQUIRE(a.max_new>=0,"Invalid resume limit")
    if a.stage=="export-droid":export_droid()
    elif a.stage=="prepare-meta":prepare_meta()
    elif a.stage=="audit":audit()
    else:
        REQUIRE(a.model is not None,"Choose native model")
        run(a.model,a.max_new)


if __name__=="__main__":
    main()
