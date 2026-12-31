"""Compare six frozen predictive checkpoints on four recorded physical corpora using shared RGB and motion menus. Evaluate retrospective observation-budget transfer for recorded motion retrieval; DROID action semantics define the cross-domain inputs. SO joint-space targets are independent of nominal forward kinematics."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from worldevidence import common_physical_planning as base
from worldevidence import physical_four_data as data
from worldevidence import physical_four_metrics as metric

FIVE_DOMAINS=(*data.DOMAINS,"ur5")
MODELS=base.protocol.MODELS
SHIFTS=base.protocol.SHIFTS
CONTROL="decoy_goal"
OUT=data.OUT
ROOT=data.ROOT
CONFIRMATORY=False
H,Q,FPS=data.HORIZON,data.QUERY,data.FPS
TIMES=metric.TIMES
require,read,write,sha=base.REQUIRE,base.READ,base.WRITE,base.SHA


def configure_confirmatory():
    global OUT,ROOT,CONFIRMATORY
    OUT=Path("/kaggle/working/output/physical-confirmatory-v2")
    ROOT=Path("/tmp/worldevidence-confirmatory-v2")
    data.ROOT=ROOT
    data.OUT=OUT
    CONFIRMATORY=True


def sources():
    return {p.name:sha(p) for p in (Path(__file__),Path(data.__file__),Path(metric.__file__),
                                    Path(base.__file__),Path(base.protocol.__file__),
                                    Path(base.hj.__file__),Path(base.robo.__file__),
                                    Path(__file__).with_name("physical_ur5_data.py"),
                                    Path(__file__).with_name("physical_confirmatory.py"),
                                    Path(__file__).with_name("physical_cohort_design.py"),
                                    Path(__file__).with_name("physical_confirmatory_gate.py"))}


def corpus(domain):
    path=OUT/domain/"corpus.json";c=read(path)
    require(c["domain"]==domain and c["fps"]==FPS and c["query"]==Q and c["horizon"]==H,
            "Different registered time grid")
    if CONFIRMATORY:
        from worldevidence.physical_cohort_design import validate_split
        spec=c["cohort_design"]
        catalog=Path(spec["catalog"])
        require(catalog.resolve().is_relative_to(ROOT.resolve()) and sha(catalog)==spec["sha256"],"Catalog changed")
        validate_split(c["records"],read(catalog)["eligible_episode_clusters"],c["split"],spec["ntest"])
    else:
        require(c["split"]==base.protocol.split(list(c["records"])),"Cohort leakage or modification")
    return c,path


def bank(domain,c):
    donor=c["split"]["donor"]
    clips=[data.clip(domain,c,eid) for eid in donor]
    actions=np.stack([x["actions"][Q:Q+H] for x in clips])
    raw=np.stack([x["raw_state"][Q:Q+H+1] for x in clips])
    require(actions.shape==(8,H,7) and np.isfinite(actions).all(),"Invalid original physical menu")
    return donor,clips,actions,raw


def observation(domain,eid,clip,shift,donors,donor_clips):
    # Camera distortion is performed once on raw bytes, not a model-specific
    # preprocessed representation. The terminal target stays clean in the five
    # registered observational shifts.
    frames=base.images(clip,domain+":"+eid,"clean" if shift==CONTROL else shift,
                       query=Q,horizon=H,times=TIMES)
    decoy=None
    if shift==CONTROL:
        import torch
        k=int.from_bytes(hashlib.sha256((domain+":"+eid+":decoy").encode()).digest()[:8],"little")%len(donors)
        frames[H]=torch.from_numpy(donor_clips[k]["frames"][Q+H].copy())
        decoy=donors[k]
    return frames,decoy


def native(name):
    kw=dict(horizon=H,times=TIMES)
    if name in ("lewm","hjepa_l2"):return base.hjepa_model(name,**kw)
    if name in base.META_MODELS:return base.meta_model(name,evaluation_fps=FPS,**kw)
    require(name=="robojepa","Unknown publisher model")
    return base.robo_model(evaluation_fps=FPS,**kw)


def contract(name,domain,cpath,donor,actions,lock):
    return dict(model=name,domain=domain,model_lock=lock,corpus_sha256=sha(cpath),
                sources=sources(),donor_ids=donor,candidates_sha256=base.array_hash(actions),
                clock_hz=FPS,horizon=H,times=list(TIMES),shifts=list(SHIFTS),negative_control=CONTROL,
                schedules={k:list(v) for k,v in metric.SCHEDULES.items()},
                conditioning="same DROID Cartesian delta interface for all domains; SO nominal proxy",
                score="recorded source-motion menu rank regret")


def check_receipt(path,cp,eid,shift):
    r=read(path)
    require(r["contract"]==sha(cp) and r["episode"]==eid and r["shift"]==shift,"Wrong native receipt")
    v=np.asarray(r["cost"])
    require(v.shape==(8,len(TIMES)) and np.isfinite(v).all() and (v>=0).all(),"Invalid native goal scores")
    require(set(r["delivered"])=={str(t) for t in (0,*TIMES)},"Missing matched image")
    return r


def run(name,domains,max_new,split_only=None):
    if CONFIRMATORY:
        from worldevidence import physical_confirmatory_gate as gate
        gate.run.configure_confirmatory()
        gate.authorize(split_only)
    import torch
    require(torch.cuda.is_available(),"Native GPU required")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    # Validate every target corpus before loading a costly model.
    for d in domains:corpus(d)
    cost,lock=native(name)
    new=0
    for domain in domains:
        c,cpath=corpus(domain);donors,dc,actions,_=bank(domain,c)
        cp=OUT/domain/name/"contract.json"
        spec=contract(name,domain,cpath,donors,actions,lock)
        if cp.exists():require(read(cp)==spec,"Checkpoint or common experiment changed")
        else:write(cp,spec)
        for split in ((split_only,) if split_only else ("calibration","test")):
            for i,eid in enumerate(c["split"][split]):
                clip=data.clip(domain,c,eid)
                for shift in (*SHIFTS,CONTROL):
                    p=OUT/domain/name/split/f"{i:03d}-{shift}.json"
                    if p.exists():
                        check_receipt(p,cp,eid,shift);continue
                    frames,decoy=observation(domain,eid,clip,shift,donors,dc)
                    # No future target state or target actions enter native scoring.
                    scores=np.asarray(cost(frames,actions,clip["states"][Q]),dtype=np.float64)
                    require(scores.shape==(8,len(TIMES)) and np.isfinite(scores).all() and (scores>=0).all(),
                            "Native checkpoint produced invalid costs")
                    write(p,dict(contract=sha(cp),episode=eid,shift=shift,decoy=decoy,
                         delivered={str(t):base.array_hash(x.numpy()) for t,x in frames.items()},cost=scores.tolist()))
                    new+=1;print(name,domain,split,i,shift,flush=True)
                    if max_new and new>=max_new:return


def audit(domains=data.DOMAINS):
    require(tuple(domains) in (data.DOMAINS,FIVE_DOMAINS),"Unregistered domain set")
    report_dir=OUT if tuple(domains)==data.DOMAINS else OUT/"five-embodiment"
    report_dir.mkdir(parents=True,exist_ok=True)
    all_results={};model_locks={};identity={}
    for domain in domains:
        c,cpath=corpus(domain);donors,dc,actions,raw=bank(domain,c)
        identity[domain]=c["identity"];all_results[domain]={}
        common={}
        for name in MODELS:
            cp=OUT/domain/name/"contract.json";spec=read(cp)
            lock=spec["model_lock"]
            require(spec==contract(name,domain,cpath,donors,actions,lock),"Experiment contract mismatch")
            if name in model_locks:require(model_locks[name]==lock,"Model checkpoint changed across physical domains")
            else:model_locks[name]=lock
            by_shift={}
            for shift in (*SHIFTS,CONTROL):
                rows={}
                for split in ("calibration","test"):
                    rows[split]=[]
                    for i,eid in enumerate(c["split"][split]):
                        clip=data.clip(domain,c,eid)
                        r=check_receipt(OUT/domain/name/split/f"{i:03d}-{shift}.json",cp,eid,shift)
                        frames,decoy=observation(domain,eid,clip,shift,donors,dc)
                        hashes={str(t):base.array_hash(x.numpy()) for t,x in frames.items()}
                        require(hashes==r["delivered"] and decoy==r["decoy"],"Delivered raw RGB does not match registered shift")
                        key=(eid,shift)
                        if key in common:require(common[key]==hashes,"Unmatched raw inputs")
                        else:common[key]=hashes
                        truth,prior=metric.truth(actions,clip["actions"][Q:Q+H],domain,raw,clip["raw_state"][Q:Q+H+1])
                        values=metric.result(r["cost"],truth,prior)
                        rows[split].append(dict(episode=eid,**values))
                by_shift[shift]=rows
            all_results[domain][name]=by_shift
    transfer={}
    for name in MODELS:
        transfer[name]={}
        for source in domains:
            source_rows=all_results[source][name]["clean"]["calibration"]
            transfer[name][source]={target:{shift:metric.transfer(source_rows,all_results[target][name][shift]["test"])
                                           for shift in SHIFTS} for target in domains}
    # Quantify matched decoy sensitivity; a worse wrong-goal score is a
    # Evaluate the specified shortcut diagnostic.
    controls={d:{m:{a:[bad[a]["rank_regret"]-good[a]["rank_regret"] for good,bad in zip(
                       all_results[d][m]["clean"]["test"],all_results[d][m][CONTROL]["test"])]
                       for a in metric.SCHEDULES} for m in MODELS} for d in domains}
    from worldevidence.physical_confirmatory import design
    power=design()
    coverage={d:len(corpus(d)[0]["split"]["test"]) for d in domains}
    # Episode counts are optimistic upper bounds on independent clusters.
    # Never compute confirmatory p-values from the curated pilot.
    power.update(status="prospective_design_only",test_episode_upper_bounds=coverage,
                 per_claim_count_gate={d:n>=power["independent_clusters_per_claim"] for d,n in coverage.items()},
                 independence_verified=False)
    media=figures(all_results,transfer,domains,report_dir)
    write(report_dir/"audit.json",dict(status="complete_matched_recorded_motion_retrieval",
          identities=identity,model_locks=model_locks,results=all_results,transfer=transfer,
          negative_control_paired_decoy_minus_clean=controls,media=media,
          confirmatory_design=power,
          limits=[f"{len(domains)} source families, six publisher checkpoints; {len(domains)*len(MODELS)*5} shifted cells and {len(domains)*len(MODELS)} clean.",
                  "No population or confirmatory inference from this audit alone; separate registered statistical analysis required.",
                  "SO nominal geometry is a proxy input; native joint truth is IQR-scaled, not measured XYZ.",
                  "Three-Hz common clock changes model training step rates; DROID camera index clock is nominal.",
                  "Frozen DROID action interface on non-DROID domains is extrapolation, not native embodiment validation.",
                  "Retrospective waypoint availability and recorded motion retrieval; not new physical outcomes or success.",
                  "No pretraining-disjoint or first-ever claim. No claim of necessary long-term memory."]))


def figures(results,transfer,domains,report_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(len(domains),6,figsize=(20,3.25*len(domains)),squeeze=False)
    for i,d in enumerate(domains):
        for j,m in enumerate(MODELS):
            ax=axs[i,j]
            for arm in (*metric.SCHEDULES,"random","minimum_motion"):
                ax.plot(SHIFTS,[np.mean([r[arm]["rank_regret"] for r in results[d][m][s]["test"]]) for s in SHIFTS],
                        marker=".",label=arm)
            ax.set_ylim(0,1);ax.set_title(d+" / "+m,fontsize=8);ax.tick_params(axis="x",rotation=45,labelsize=7)
            if j==0:ax.set_ylabel("Rank regret")
    axs[0,0].legend(fontsize=6);fig.tight_layout();fig.savefig(report_dir/"physical_shift_regret.svg");plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(12,8),squeeze=False)
    for ax,m in zip(axs.flat,MODELS):
        a=np.asarray([[np.mean([transfer[m][s][t][k]["extra_regret"] for k in SHIFTS[1:]]) for t in domains] for s in domains])
        im=ax.imshow(a,vmin=0,vmax=1)
        ax.set_xticks(range(len(domains)),domains,rotation=30);ax.set_yticks(range(len(domains)),domains);ax.set_title(m,fontsize=9)
        for i in range(len(domains)):
            for j in range(len(domains)):ax.text(j,i,f"{a[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if a[i,j]>.5 else "black")
    fig.colorbar(im,ax=axs.ravel().tolist(),label="Extra rank regret");fig.savefig(report_dir/"physical_evidence_transfer.svg",bbox_inches="tight");plt.close(fig)
    media={}
    # Publish representative actual recorded query and selected donor frames,
    # not generated outcomes or purported new robot success/failure.
    for d in domains:
        c,_=corpus(d);donors,dc,_,_=bank(d,c)
        fig,axs=plt.subplots(2,6,figsize=(16,5),squeeze=False)
        for j,m in enumerate(MODELS):
            rows=results[d][m]["noise"]["test"]
            for i,fn in enumerate((min,max)):
                row=fn(rows,key=lambda r:r["uniform"]["rank_regret"])
                q=data.clip(d,c,row["episode"]);k=row["uniform"]["indices"][0]
                image=np.concatenate([q["frames"][Q+H],dc[k]["frames"][Q+H]],axis=-1)
                axs[i,j].imshow(image.transpose(1,2,0));axs[i,j].axis("off")
                path=report_dir/"recorded_examples"/d/m/("low-regret.mp4" if i==0 else "high-regret.mp4")
                record_movie(path,q["frames"][Q:Q+H+1],dc[k]["frames"][Q:Q+H+1])
                media[str(path.relative_to(report_dir))]=dict(sha256=sha(path),query=row["episode"],donor=donors[k],
                    rank_regret=row["uniform"]["rank_regret"],tied_indices=row["uniform"]["indices"],
                    meaning="Actual query and donor recordings, side by side; no new physical execution")
                axs[i,j].set_title(f"{m}\n{'low' if i==0 else 'high'} regret {row['uniform']['rank_regret']:.2f}",fontsize=8)
        fig.suptitle(d+": recorded query goal (left), selected recorded donor goal (right); not robot execution")
        fig.tight_layout();fig.savefig(report_dir/(d+"_retrieval_examples.png"),dpi=160);plt.close(fig)
    for p in sorted(report_dir.glob("*.svg"))+sorted(report_dir.glob("*_retrieval_examples.png")):
        media[str(p.relative_to(report_dir))]=dict(sha256=sha(p))
    return media


def record_movie(path,query,donor):
    import subprocess
    require(query.shape==donor.shape and query.dtype==donor.dtype==np.uint8 and query.shape[:2]==(H+1,3),"Invalid source clips for video")
    frames=np.concatenate([query,donor],axis=-1).transpose(0,2,3,1)
    n,h,w,_=frames.shape
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial.mp4")
    subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
                    "-video_size",f"{w}x{h}","-framerate",str(FPS),"-i","-","-an","-c:v","libx264",
                    "-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2","-pix_fmt","yuv420p",str(tmp)],
                   input=np.ascontiguousarray(frames).tobytes(),check=True)
    require(tmp.stat().st_size>0,"Empty physical-recording video")
    os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("run","audit"))
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--domain",choices=FIVE_DOMAINS)
    p.add_argument("--five",action="store_true",help="Separate five-embodiment extension; original four retained")
    p.add_argument("--confirmatory",action="store_true")
    p.add_argument("--split",choices=("calibration","test"))
    p.add_argument("--max-new",type=int,default=0)
    a=p.parse_args()
    require(a.max_new>=0,"Negative resume limit")
    os.environ.setdefault("HF_HOME",str(ROOT/"hf-cache"));os.environ.setdefault("TORCH_HOME",str(ROOT/"torch-cache"))
    if a.confirmatory:
        configure_confirmatory()
        require(a.five,"Confirmatory family must include all five domains")
    if a.stage=="audit":audit(FIVE_DOMAINS if a.five else data.DOMAINS)
    else:
        require(a.model is not None,"Specify publisher model")
        run(a.model,(a.domain,) if a.domain else (FIVE_DOMAINS if a.five else data.DOMAINS),a.max_new,a.split)


if __name__=="__main__":main()
