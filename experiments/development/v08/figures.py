"""Visualize paired action branches and aggregate physical-effect error."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .branch_model_v8 import sha,read
def save(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=240,bbox_inches="tight",facecolor="white")
    fig.savefig(out/(name+".svg"),bbox_inches="tight",facecolor="white");plt.close(fig)
def main():
    ap=argparse.ArgumentParser()
    for name in ("physical","evaluation","out"):ap.add_argument("--"+name,type=Path,required=True)
    a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    c=json.loads((a.evaluation/"complete.json").read_text())
    if c["records"]!=92160 or sha(a.evaluation/"records.json")!=c["records_sha"]:raise RuntimeError("Incomplete evaluation")
    m=json.loads((a.physical/"manifest.json").read_text());rows=json.loads((a.evaluation/"records.json").read_text())
    summaries=json.loads((a.evaluation/"summary.json").read_text());selected=[]
    splits=[s for s in m["design"] if s not in ("train","validation")]
    for ti,task in enumerate(m["tasks"]):
        for split in splits:
            seed=m["design"][split][0]+ti*10000;p=a.physical/task/split/f"{seed}.npz";d=read(p)
            rr=[r for r in rows if r["task"]==task and r["split"]==split and r["seed"]==seed and r["condition"]=="clean" and r["horizon"]==4 and r["scope"]=="both"]
            methods=("blind","absolute","effect");pred={k:np.mean([r["predicted_positions_m"] for r in rr if r["mode"]==k],axis=0) for k in methods}
            if any(v.shape!=(4,3) for v in pred.values()) or len(rr)!=9:raise RuntimeError("Missing forecast records")
            fig,ax=plt.subplots(4,5,figsize=(13,10),gridspec_kw={"width_ratios":[1,1,1,1,1.45]})
            for b in range(4):
                frames=[d["past"][-1],d["future"][b,0],d["future"][b,1],d["future"][b,-1]]
                for j,im in enumerate(frames):
                    x=ax[b,j];x.imshow(im);x.set_xticks([]);x.set_yticks([])
                    if b==0:x.set_title(("Shared step 24","Step 32","Step 40","Step 56")[j])
                    if j==0:x.set_ylabel("Idle" if b==0 else f"Intervention {b}")
                x=ax[b,-1];raw=d["raw"][b,24:,3:5];center=d["table_center"];size=d["table_size"]
                x.add_patch(Rectangle(center-size,*(2*size),fill=False,edgecolor=".6"));x.plot(raw[:,0],raw[:,1],color="black",label="Measured path")
                x.scatter(*d["goal"],marker="*",s=70,label="Goal");x.scatter(*raw[-1],marker="s",label="Actual end")
                for k in methods:x.scatter(*pred[k][b,:2],marker="x",s=35,label=k)
                x.set_aspect("equal",adjustable="datalim");x.tick_params(labelsize=7);x.set_title("Predicted vs actual XY",fontsize=9)
                if b==0:x.legend(fontsize=6,loc="best")
            fig.suptitle(f"{task} | {split} | seed {seed} | real executed branches, mean 3 model seeds");fig.tight_layout(rect=(0,0,1,.96))
            save(fig,out,f"{task}-{split}-branches")
            selected.append(dict(task=task,split=split,seed=seed,source_sha=sha(p)))
        fig,axes=plt.subplots(1,2,figsize=(12,4.5));x=np.arange(len(splits));width=.25
        for j,metric in enumerate(("effect_rmse_m","regret")):
            for i,mode in enumerate(methods):
                v=np.asarray([[summaries[f"both/{mode}/{task}/{s}/clean/4"][metric][k] for k in ("mean","lo","hi")] for s in splits])
                axes[j].bar(x+(i-1)*width,v[:,0],width,label=mode,yerr=np.maximum(0,np.stack([v[:,0]-v[:,1],v[:,2]-v[:,0]])),capsize=2)
            axes[j].set_xticks(x,splits,rotation=20,ha="right");axes[j].set_title("Physical effect RMSE (m)" if j==0 else "Actual decision regret");axes[j].grid(axis="y",alpha=.2)
        axes[1].legend();fig.suptitle(f"{task} | all 32 held-out contexts per cohort");fig.tight_layout();save(fig,out,f"{task}-aggregate")
    (out/"complete.json").write_text(json.dumps(dict(status="actual_v8_branch_figures",selected=selected,records_sha=c["records_sha"],selection="First test seed in each task/cohort; all branches. Predictions are numerical points, not generated future frames."),indent=2))
if __name__=="__main__":main()
