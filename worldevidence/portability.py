"""Compare action-trace portability and feedback using native simulator executions, publisher policy interfaces and independent evaluation cohorts."""
import argparse
import itertools
import time
import zipfile
from pathlib import Path

from worldevidence import return_v17 as r
from worldevidence import return_v17_metrics as m

ORDERS=("CC","AB","BA")
CONTROLS=("wrong_instruction","frozen_rgb","both")
ARMS=tuple(("live",s,s) for s in ORDERS)+tuple(
    ("replay",s,t) for s,t in itertools.product(ORDERS,repeat=2))+tuple(
    (c,"CC","CC") for c in CONTROLS)
PROFILES={"pilot":(0,1),"full":(2,3,4,5,6,7,8,9)}
check,read,write,sha=r.check,r.read,r.write,r.sha

def estimands(outcomes):
    if set(outcomes)!=set(ARMS) or any(type(v) is not bool for v in outcomes.values()):
        raise ValueError("Complete binary native outcomes required")
    y={k:int(v) for k,v in outcomes.items()}
    if any(y["live",s,s]!=y["replay",s,s] for s in ORDERS):
        raise ValueError("Diagonal replay failed")
    # All preassigned contexts, no filtering on observed successes.
    off=[(s,t) for s,t in itertools.product(ORDERS,repeat=2) if s!=t]
    # Exact initial public input identity is checked by matched().
    # Retrospective finite trace menu: no future outcome is sent to policy.
    informed=sum(max(y["replay",s,t] for s in ORDERS) for t in ORDERS)/3
    shared=max(sum(y["replay",s,t] for t in ORDERS)/3 for s in ORDERS)
    return dict(informed_trace_oracle=informed,shared_trace_oracle=shared,
        finite_trace_information_gap=max(0.0,informed-shared),live_mean=sum(y["live",s,s] for s in ORDERS)/3,
        off_diagonal_replay_mean=sum(y["replay",s,t] for s,t in off)/6,
        feedback_advantage=sum(y["live",t,t]-y["replay",s,t] for s,t in off)/6,
        nominal_trace_break=sum(y["live","CC","CC"]*(1-y["replay","CC",t]) for t in ("AB","BA"))/2,
        reciprocal_order_transport=(y["replay","AB","BA"]+y["replay","BA","AB"])/2,
        all_live_success=int(all(y["live",s,s] for s in ORDERS)),
        all_replay_success=int(all(y["replay",s,t] for s,t in itertools.product(ORDERS,repeat=2))),
        instruction_dependence=y["live","CC","CC"]-y["wrong_instruction","CC","CC"],
        visual_dependence=y["live","CC","CC"]-y["frozen_rgb","CC","CC"],
        joint_control_success=y["both","CC","CC"])

def configure(version,profile):
    if version==17:
        r.configure();r.preflight_gate()
        contexts=[dict(suite=s,task=t,start=i,variant=None,cluster=t)
            for s,t,i in itertools.product(r.SUITES,PROFILES[profile],(26,27))]
        parent=r.OUT/"protocol.json"
    else:
        from worldevidence import plus_v18 as p
        p.configure();c=p.contract();p.gate(c)
        contexts=[dict(suite=v["suite"],task=v["index"],start=0,variant=v,cluster=v["base_task"])
            for v in c["entries"][profile]]
        parent=r.OUT/"protocol.json"
    # A separate acquisition of the same official V18 variant IDs and start;
    # no existing outcome is consumed and no unsupported additional start assumed.
    # Preflight receipts are the sole same-version prerequisite.
    root=r.ROOT/"portability"/profile
    out=r.OUT/"portability"/profile
    root.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    from lerobot.envs.libero import _get_suite
    for x in contexts:
        s=_get_suite(x["suite"])
        target=s.get_task(x["task"]).language
        if version==18:
            other=[(v["index"],v["instruction"]) for v in c["entries"]["preflight"]
                   if v["suite"]==x["suite"] and v["parent"]!=x["variant"]["parent"] and v["instruction"]!=target]
        else:
            other=[(i,s.get_task(i).language) for i in range(len(s.tasks))
                   if i!=x["task"] and s.get_task(i).language!=target]
        check(other,"No native alternate instruction")
        # Fixed first distinct task; not chosen after observing any model.
        x["wrong_task"],x["wrong_instruction"]=other[0]
        x["instruction"]=target
    spec=dict(version=version,profile=profile,contexts=contexts,models=list(r.MODELS),
        arms=[list(a) for a in ARMS],source=r.source_identity(),
        portability_sha256=sha(Path(__file__)),preflight_contract=sha(parent))
    lock=out/"contract.json"
    if lock.exists():check(read(lock)==spec,"Portability contract changed")
    else:write(lock,spec)
    return root,out,spec

def directory(root,name,x,arm):
    return root/name/x["suite"]/str(x["task"])/str(x["start"])/("-".join(arm))

def challenge(x,arm):
    kind,source,target=arm
    if kind=="live":return None
    if kind=="replay":return dict(arm="replay",source_order=source)
    q=dict(arm=kind)
    if kind in ("wrong_instruction","both"):q["instruction"]=x["wrong_instruction"]
    return q

def verify(root,name,x,arm):
    d=directory(root,name,x,arm)
    q,z=r.verify(d,name,x["suite"],x["task"],x["start"],arm[2],False,
        variant=x["variant"],challenge=challenge(x,arm))
    check(q["instruction"]==x["instruction"],"Native task instruction changed")
    return q,z

def run(root,spec,name,suite,max_new):
    import numpy as np
    loaded=r.load(name,suite,prepare_assets=spec["version"]==17)
    count=0
    for x in (v for v in spec["contexts"] if v["suite"]==suite):
        for arm in ARMS:
            d=directory(root,name,x,arm)
            if (d/"complete.json").exists():verify(root,name,x,arm);continue
            if d.exists():d.rename(d.with_name(d.name+"-incomplete-"+str(time.time_ns())))
            trace=None
            if arm[0]=="replay":
                _,z=verify(root,name,x,("live",arm[1],arm[1]))
                trace=z["actions"]
            r.episode(name,suite,x["task"],x["start"],arm[2],False,loaded,d,
                variant=x["variant"],challenge=challenge(x,arm),replay=trace)
            verify(root,name,x,arm)
            count+=1
            if max_new and count>=max_new:return

def matched(root,name,x):
    import numpy as np
    records={};traces={}
    for arm in ARMS:records[arm],traces[arm]=verify(root,name,x,arm)
    initial=traces["live","CC","CC"]
    for arm,z in traces.items():
        for k in ("first_rgb","states","observation_hash"):
            np.testing.assert_array_equal(z[k] if k=="first_rgb" else z[k][0],
                                          initial[k] if k=="first_rgb" else initial[k][0])
        if arm[0]!="replay":continue
        donor=traces["live",arm[1],arm[1]]
        n=len(z["actions"])
        check(n<=len(donor["actions"]),"Replay exceeded donor controls")
        np.testing.assert_array_equal(z["actions"],donor["actions"][:n])
        if arm[1]==arm[2]:
            # Independent execution of recorded commands must reproduce the
            # full observable trace. A mismatch invalidates the comparison.
            for k in ("actions","states","observation_hash","eef"):
                np.testing.assert_array_equal(z[k],donor[k])
            check(records[arm]["success"]==records["live",arm[1],arm[1]]["success"],
                "Diagonal replay outcome differs")
    return records,traces,estimands({a:q["success"] for a,q in records.items()})

def audit(root,out,spec):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    initial={};result={};figures=out/"figures";figures.mkdir(exist_ok=True)
    for name in spec["models"]:
        rows=[];groups={};matrices={}
        for x in spec["contexts"]:
            records,traces,values=matched(root,name,x)
            key=(x["suite"],x["task"],x["start"]);s=x["suite"]
            z=traces["live","CC","CC"]
            if key not in initial:initial[key]=(z["states"][0],z["first_rgb"],z["observation_hash"][0])
            else:
                for a,b in zip(initial[key],(z["states"][0],z["first_rgb"],z["observation_hash"][0])):
                    np.testing.assert_array_equal(a,b)
            rows.append(dict(context=x,metrics=values,arms=[dict(arm=list(a),receipt=records[a],
                donor_steps=records["live",a[1],a[1]]["steps"] if a[0]=="replay" else None,
                donor_exhausted=records[a]["steps"]==records["live",a[1],a[1]]["steps"] if a[0]=="replay" else None) for a in ARMS]))
            for k,v in values.items():groups.setdefault(k,{}).setdefault(s,{}).setdefault(x["cluster"],[]).append(v)
            matrices.setdefault(s,[]).append([[int(records["replay",a,b]["success"]) for b in ORDERS] for a in ORDERS])
            # Predetermined first context per suite, not cherry-picked recovery.
            if x==next(q for q in spec["contexts"] if q["suite"]==s):
                fig,axs=plt.subplots(3,3,figsize=(12,9))
                for i,a in enumerate(ORDERS):
                    for j,b in enumerate(ORDERS):
                        arm=("replay",a,b);q=records[arm];ax=axs[i,j]
                        with Image.open(directory(root,name,x,arm)/"start-end.png") as im:ax.imshow(im)
                        ax.set_title(f"{a} to {b}: {'success' if q['success'] else 'failure'}");ax.axis("off")
                fig.tight_layout();fig.savefig(figures/f"{name}-{s}-replay.png",dpi=150);plt.close(fig)
                fig,axs=plt.subplots(1,4,figsize=(14,4))
                for ax,c in zip(axs,("live",*CONTROLS)):
                    arm=(c,"CC","CC");q=records[arm]
                    with Image.open(directory(root,name,x,arm)/"start-end.png") as im:ax.imshow(im)
                    ax.set_title(f"{c}: {'success' if q['success'] else 'failure'}");ax.axis("off")
                fig.tight_layout();fig.savefig(figures/f"{name}-{s}-controls.png",dpi=150);plt.close(fig)
                fig,axs=plt.subplots(1,3,figsize=(13,4))
                all_xy=np.concatenate([z["eef"][:,:2] for z in traces.values()])
                lo=all_xy.min(0)-.01;hi=all_xy.max(0)+.01
                for ax,b in zip(axs,ORDERS):
                    for a in ORDERS:
                        z=traces["replay",a,b]["eef"];ax.plot(z[:,0],z[:,1],label=a)
                        ax.scatter(z[-1,0],z[-1,1],s=9)
                    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),title=f"Target {b}",xlabel="EEF x (m)",ylabel="EEF y (m)")
                    ax.set_aspect("equal");ax.legend()
                fig.tight_layout();fig.savefig(figures/f"{name}-{s}-paths.svg");plt.close(fig)
        result[name]=dict(contexts=len(rows),episodes=len(rows)*len(ARMS),rows=rows,
            replay_matrix={s:np.mean(v,axis=0).tolist() for s,v in matrices.items()},
            contrasts={k:m.bootstrap_task_macro(v) for k,v in groups.items()})
    write(out/"audit.json",dict(status="complete_native_trace_portability_panel",
        contract_sha256=sha(out/"contract.json"),results=result,
        limits="Finite simulator trace transport and feedback controls; donor traces have unequal realized lengths. Diagonal observable replay verified, not all hidden engine state. Frozen RGB retains live proprioception. Wrong instructions may be infeasible. No proof of absence of shortcuts, exact memory necessity, hardware success or first-ever priority."))
    print("Audited native outcomes",sum(q["episodes"] for q in result.values()))

def publish(root,out,spec,name,suite):
    import os
    import shutil
    files=[]
    for x in (v for v in spec["contexts"] if v["suite"]==suite):
        records,_,_=matched(root,name,x)
        for a,q in records.items():
            d=directory(root,name,x,a)
            files.extend(d/f for f in (*q["files"],"complete.json"))
    dest=out/f"{name}-{suite}-evidence.zip"
    check(shutil.disk_usage(out).free>sum(p.stat().st_size for p in files)+2**27,"Output quota insufficient")
    tmp=dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_STORED) as z:
        for p in files:z.write(p,p.relative_to(root))
        z.write(out/"contract.json","contract.json")
        z.write(r.OUT/"model-locks"/f"{name}-{suite}.json","model-lock.json")
    with zipfile.ZipFile(tmp) as z:check(z.testzip() is None,"Evidence ZIP invalid")
    os.replace(tmp,dest);write(dest.with_suffix(".json"),dict(sha256=sha(dest),bytes=dest.stat().st_size))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("run","audit","publish"))
    p.add_argument("--version",type=int,choices=(17,18),required=True)
    p.add_argument("--profile",choices=PROFILES,default="pilot")
    p.add_argument("--model",choices=r.MODELS);p.add_argument("--suite",choices=r.SUITES)
    p.add_argument("--max-new",type=int,default=0)
    a=p.parse_args()
    if a.max_new<0:p.error("Negative budget")
    root,out,spec=configure(a.version,a.profile)
    if a.stage=="audit":audit(root,out,spec);return
    if not a.model or not a.suite or a.suite not in {x["suite"] for x in spec["contexts"]}:
        p.error("Registered model and suite required")
    if a.stage=="run":run(root,spec,a.model,a.suite,a.max_new)
    else:publish(root,out,spec,a.model,a.suite)

if __name__=="__main__":main()
