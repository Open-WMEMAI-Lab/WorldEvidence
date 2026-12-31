"""Generate figures from completed V6 simulation and RGB records."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def load(p):
    marker=json.loads(p.with_suffix(".json").read_text())
    if sha(p)!=marker["sha256"]:raise RuntimeError(f"Shard mismatch: {p}")
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def ci(x):
    rng=np.random.default_rng(20261125);b=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
    return [float(x.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))]
def save(fig,out,name):
    fig.savefig(out/(name+".png"),dpi=240,bbox_inches="tight",facecolor="white")
    fig.savefig(out/(name+".svg"),bbox_inches="tight",facecolor="white")
    plt.close(fig)
def sheet(rows,steps,out,name,title):
    fig,ax=plt.subplots(len(rows),len(steps)+1,figsize=(14,2.4*len(rows)),squeeze=False,
                        gridspec_kw={"width_ratios":[1]*len(steps)+[1.4]})
    for i,(method,d,r) in enumerate(rows):
        for j,t in enumerate(steps):
            a=ax[i,j];a.imshow(r[t//8]);a.set_xticks([]);a.set_yticks([])
            if i==0:a.set_title(f"Step {t}",fontsize=10)
            if j==0:a.set_ylabel(method,fontsize=10)
        a=ax[i,-1];pos=d["raw"][:,3:5];goal=d["goal"];c=d["table_center"];s=d["table_size"]
        a.add_patch(Rectangle(c-s,*(2*s),fill=False,edgecolor=".6",lw=.8))
        a.plot(pos[:,0],pos[:,1],lw=1.4,label="Object path")
        a.scatter(*pos[0],s=15,label="Start");a.scatter(*pos[-1],s=22,marker="s",label="End")
        a.scatter(*goal,s=55,marker="*",label="Goal")
        a.set_aspect("equal",adjustable="datalim");a.tick_params(labelsize=6)
        a.set_title(f'U={float(d["utility"]):.3f} | '+("success" if bool(d["success"]) else "failure"),fontsize=9)
        if i==0:a.legend(fontsize=6,loc="best")
        a.set_xlabel("x (m)",fontsize=7);a.set_ylabel("y (m)",fontsize=7)
    fig.suptitle(title,fontsize=13);fig.tight_layout(rect=(0,0,1,.95));save(fig,out,name)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--rgb",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    root,rgb,out=a.data,a.rgb,a.out;out.mkdir(parents=True,exist_ok=True)
    m=json.loads((root/"manifest.json").read_text());rm=json.loads((rgb/"manifest.json").read_text())
    done=json.loads((root/"complete.json").read_text());rd=json.loads((rgb/"complete.json").read_text())
    ds=sha(root/"manifest.json")
    if m["protocol"]!="continuous-fetch-v6" or done["manifest_sha"]!=ds or rm["physical_manifest_sha"]!=ds or rd["manifest_sha"]!=sha(rgb/"manifest.json") or rd["episodes"]!=2560 or rd["frames"]!=38400:raise RuntimeError("Incomplete or mismatched V6 data")
    steps=(0,24,56,80,112);methods=m["methods"];splits=[s for s in m["design"] if s not in ("train","validation")]
    selection=[];metrics={};summary=json.loads((root/"summary.json").read_text())
    count=0
    for ti,task in enumerate(m["tasks"]):
        metrics[task]={}
        for split,(start,n) in m["design"].items():
            vals={k:[] for k in methods}
            first=start+10000*ti;rows=[]
            for i in range(first,first+n):
                for method in (["random"] if split in ("train","validation") else methods):
                    rel=Path(task)/split/f"{i}-{method}.npz";p=root/rel;rp=rgb/rel
                    d=load(p);r=load(rp)["rgb"]
                    if json.loads(rp.with_suffix(".json").read_text())["physical_sha"]!=sha(p) or r.shape!=(15,128,128,3) or r.dtype!=np.uint8:raise RuntimeError("RGB correspondence failed")
                    count+=1
                    if split in splits:
                        dist=np.linalg.norm(d["raw"][-1,3:5]-d["goal"]);support=bool(d["support"][-1])
                        u=max(0,1-dist/.2)*support;s=float(dist<=.03 and support)
                        np.testing.assert_allclose([u,s],[float(d["utility"]),float(d["success"])],atol=1e-12,rtol=0)
                        vals[method].append([u,s])
                        if i==first:
                            rows.append((method,d,r));selection.append(dict(task=task,split=split,seed=i,method=method,physical_sha=sha(p),rgb_sha=sha(rp),utility=u,success=s))
            if split not in splits:continue
            metrics[task][split]={}
            for method in methods:
                v=np.asarray(vals[method]);metrics[task][split][method]=[ci(v[:,j]) for j in range(2)]
                for j,key in enumerate(("utility","success")):
                    expected=summary[task][split][method][key]
                    np.testing.assert_allclose(metrics[task][split][method][j],[expected[k] for k in ("mean","lo","hi")],atol=1e-10,rtol=0)
            sheet(rows,steps,out,f"{task}-{split}-trajectory",f"{task} | {split} | fixed first test seed {first} | actual rendered frames")
            print("Verified figure:",task,split,flush=True)
    if count!=2560:raise RuntimeError("Missing episodes")
    for task in m["tasks"]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.2),sharey=True)
        x=np.arange(len(splits));width=.19
        for j,key in enumerate(("utility","success")):
            ax=axes[j]
            for i,method in enumerate(methods):
                v=np.asarray([metrics[task][s][method][j] for s in splits]);mean=v[:,0]
                ax.bar(x+(i-1.5)*width,mean,width,label=method,yerr=np.maximum(0,np.stack([mean-v[:,1],v[:,2]-mean])),capsize=2)
            ax.set_xticks(x,splits,rotation=20,ha="right");ax.set_ylim(0,1.05);ax.set_title(key.capitalize());ax.grid(axis="y",alpha=.2)
        axes[0].set_ylabel("Measured value");axes[1].legend(fontsize=8)
        fig.suptitle(f"{task}: all 32 paired test contexts per cohort | pointwise 95% bootstrap intervals")
        fig.tight_layout();save(fig,out,f"{task}-aggregate")
    (out/"complete.json").write_text(json.dumps(dict(status="verified_actual_v6_figures",physical_manifest_sha=ds,rgb_manifest_sha=rd["manifest_sha"],episodes_checked=count,frames_checked=count*15,selection_rule="first seed in every held-out cohort, all four methods; no outcome selection",selected=selection,metrics=metrics),indent=2))
if __name__=="__main__":main()
