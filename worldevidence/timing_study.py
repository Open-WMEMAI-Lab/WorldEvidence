"""Evaluate native observation timing."""
import argparse
import itertools
import time
import os
import shutil
import zipfile
from pathlib import Path

from worldevidence import portability as p
from worldevidence import return_v17 as r
from worldevidence import return_v17_metrics as stats
from worldevidence import timing_metrics as m

check,read,write,sha=r.check,r.read,r.write,r.sha

def configure(version,profile):
    parent,parent_out,spec=p.configure(version,profile)
    root=parent.parent/"timing"/profile
    out=parent_out.parent/"timing"/profile
    root.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    # Reuse official context IDs and preflight only, never portability outcomes.
    c=dict(version=version,profile=profile,models=spec["models"],contexts=spec["contexts"],
        native_source=spec["source"],preflight=spec["preflight_contract"],
        timing_source=sha(Path(m.__file__)),runner_source=sha(Path(__file__)),
        block=m.BLOCK,budget=m.BUDGET,arms=[list(a) for a in m.ARMS])
    lock=out/"contract.json"
    if lock.exists():check(read(lock)==c,"Timing contract changed")
    else:write(lock,c)
    return root,out,c

def directory(root,name,x,arm):
    return root/name/x["suite"]/str(x["task"])/str(x["start"])/("-".join(arm))

def challenge(arm):return dict(arm="timing",timing=arm[1])

def verify(root,name,x,arm):
    d=directory(root,name,x,arm)
    return r.verify(d,name,x["suite"],x["task"],x["start"],arm[0],False,
        variant=x["variant"],challenge=challenge(arm))

def run(root,c,name,suite,max_new):
    loaded=r.load(name,suite,prepare_assets=c["version"]==17)
    n=0
    for x in (v for v in c["contexts"] if v["suite"]==suite):
        for arm in m.ARMS:
            d=directory(root,name,x,arm)
            if (d/"complete.json").exists():verify(root,name,x,arm);continue
            if d.exists():d.rename(d.with_name(d.name+"-incomplete-"+str(time.time_ns())))
            r.episode(name,suite,x["task"],x["start"],arm[0],False,loaded,d,
                variant=x["variant"],challenge=challenge(arm))
            verify(root,name,x,arm);n+=1
            if max_new and n>=max_new:return

def matched(root,name,x):
    import numpy as np
    rec={};traces={};age={}
    for arm in m.ARMS:
        rec[arm],traces[arm]=verify(root,name,x,arm)
        with np.load(directory(root,name,x,arm)/"trace.npz",allow_pickle=False) as z:
            n=rec[arm]["steps"];idx=z["delivery_indices"]
            np.testing.assert_array_equal(idx,m.indices(n,arm[1]))
            a=np.arange(n)-idx
            age[arm]=dict(refreshes=sum(m.refresh(t,arm[1]) for t in range(n)),
                mean_age_steps=float(a.mean()),max_age_steps=int(a.max()),
                complete_budget_blocks=(n-1)//m.BLOCK,actual_steps=n)
    first=traces["CC","full"]
    for z in traces.values():
        np.testing.assert_array_equal(z["first_rgb"],first["first_rgb"])
        np.testing.assert_array_equal(z["states"][0],first["states"][0])
        check(z["observation_hash"][0]==first["observation_hash"][0],"Initial observation mismatch")
    return rec,traces,age,m.contrasts({a:v["success"] for a,v in rec.items()})

def audit(root,out,c):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    figures=out/"figures";figures.mkdir(exist_ok=True)
    initial={};result={}
    for name in c["models"]:
        groups={};rows=[]
        for x in c["contexts"]:
            rec,z,age,values=matched(root,name,x)
            key=(x["suite"],x["task"],x["start"])
            first=z["CC","full"];now=(first["states"][0],first["first_rgb"],first["observation_hash"][0])
            if key in initial:
                for a,b in zip(now,initial[key]):np.testing.assert_array_equal(a,b)
            else:initial[key]=now
            rows.append(dict(context=x,metrics=values,arms=[dict(arm=list(a),receipt=rec[a],exposure=age[a]) for a in m.ARMS]))
            for k,v in values.items():
                groups.setdefault(k,{}).setdefault(x["suite"],{}).setdefault(x["cluster"],[]).append(v)
            if x==next(q for q in c["contexts"] if q["suite"]==x["suite"]):
                fig,axs=plt.subplots(3,4,figsize=(14,9))
                for ax,a in zip(axs.flat,m.ARMS):
                    with Image.open(directory(root,name,x,a)/"start-end.png") as im:ax.imshow(im)
                    ax.set_title(f"{a[0]} / {a[1]}: {'success' if rec[a]['success'] else 'failure'}",fontsize=9)
                    ax.axis("off")
                fig.tight_layout();fig.savefig(figures/f"{name}-{x['suite']}-rgb.png",dpi=160);plt.close(fig)
                fig,axs=plt.subplots(1,3,figsize=(12,4))
                allxy=np.concatenate([v["eef"][:,:2] for v in z.values()])
                lo=allxy.min(0)-.01;hi=allxy.max(0)+.01
                for ax,o in zip(axs,m.ORDERS):
                    for a in m.TIMINGS:
                        path=z[o,a]["eef"];ax.plot(path[:,0],path[:,1],label=a);ax.scatter(*path[-1,:2],s=10)
                    ax.set(title=o,xlabel="EEF x (m)",ylabel="EEF y (m)",xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]))
                    ax.set_aspect("equal");ax.legend(fontsize=7)
                fig.tight_layout();fig.savefig(figures/f"{name}-{x['suite']}-paths.svg");plt.close(fig)
        result[name]=dict(contexts=len(rows),episodes=len(rows)*len(m.ARMS),rows=rows,
            contrasts={k:stats.bootstrap_task_macro(v) for k,v in groups.items()})
    labels=list(c["models"])
    keys=["early_late_shift_interaction","uniform_early_shift_interaction","uniform_late_shift_interaction","full_uniform_shift_interaction"]
    fig,ax=plt.subplots(figsize=(9,4))
    data=np.asarray([[result[n]["contrasts"][k]["mean"] for k in keys] for n in labels])
    im=ax.imshow(data,vmin=-2,vmax=2,cmap="coolwarm",aspect="auto")
    ax.set_xticks(range(len(keys)),["Early-late","Uniform-early","Uniform-late","Full-uniform"])
    ax.set_yticks(range(len(labels)),labels)
    for i,j in itertools.product(range(len(labels)),range(len(keys))):ax.text(j,i,f"{data[i,j]:.2f}",ha="center",va="center")
    fig.colorbar(im,ax=ax,label="Shift interaction (success probability)")
    fig.tight_layout();fig.savefig(figures/"timing-interactions.svg");plt.close(fig)
    write(out/"audit.json",dict(status="complete_native_timing_panel",contract_sha256=sha(out/"contract.json"),
        results=result,limits="Scheduled delivery of authentic simulator RGB with live proprioception. Equal refresh counts per complete block, not necessarily equal realized exposure under early terminal events. Not equal native processing latency, hardware safety or proof of episodic memory. Task-cluster intervals exploratory for small cohorts."))
    print("Audited native timing episodes:",sum(v["episodes"] for v in result.values()))

def publish(root,out,c,name,suite):
    files=[]
    for x in (v for v in c["contexts"] if v["suite"]==suite):
        rec,_,_,_=matched(root,name,x)
        for arm,q in rec.items():
            d=directory(root,name,x,arm);files.extend(d/f for f in (*q["files"],"complete.json"))
    check(files,"Empty cohort")
    dest=out/f"{name}-{suite}-timing.zip";tmp=dest.with_suffix(".partial")
    check(shutil.disk_usage(out).free>sum(f.stat().st_size for f in files)+2**27,"Insufficient output storage")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
        for f in files:z.write(f,f.relative_to(root))
        z.write(out/"contract.json","contract.json")
        z.write(r.OUT/"model-locks"/f"{name}-{suite}.json","model-lock.json")
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None,"Corrupt evidence ZIP")
    os.replace(tmp,dest);write(dest.with_suffix(".json"),dict(sha256=sha(dest),bytes=dest.stat().st_size))

def main():
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=("run","audit","publish"))
    a.add_argument("--version",type=int,choices=(17,18),required=True)
    a.add_argument("--profile",choices=p.PROFILES,default="pilot")
    a.add_argument("--model",choices=r.MODELS);a.add_argument("--suite",choices=r.SUITES)
    a.add_argument("--max-new",type=int,default=0);q=a.parse_args()
    if q.max_new<0:a.error("Negative budget")
    root,out,c=configure(q.version,q.profile)
    if q.stage=="audit":audit(root,out,c);return
    if not q.model or q.suite not in {x["suite"] for x in c["contexts"]}:a.error("Registered model and suite required")
    if q.stage=="run":run(root,c,q.model,q.suite,q.max_new)
    else:publish(root,out,c,q.model,q.suite)

if __name__=="__main__":main()
