"""Exact-query-alias history intervention on six frozen native policies.

Physical prelude is executed using a fixed native donor command sequence.
Shadow inference receives the observations without controlling the prelude.
A fresh native reset makes the query observation identical to its original start.
"""
import argparse
import itertools
import time
from pathlib import Path
from worldevidence import portability as p
from worldevidence import return_v17 as r
from worldevidence import return_v17_metrics as m
from worldevidence import confirmatory_design as design

ORDERS=("AB","BA")
ARMS=tuple(itertools.product(ORDERS,ORDERS,(False,True)))
check,read,write,sha=r.check,r.read,r.write,r.sha

def key(x):return f"{x['suite']}/{x['task']}/{x['start']}"

def contract(root,out,spec):
    import numpy as np
    dest=out/"history-probe-contract.json";rows=[]
    # Freeze common eligibility across ALL six policies before any probe.
    # The rule uses only donor trace lengths, not outcomes.
    for x in spec["contexts"]:
        donors={}
        for name in spec["models"]:
            q,z=p.verify(root,name,x,("live","CC","CC"))
            d=p.directory(root,name,x,("live","CC","CC"))
            donors[name]=dict(steps=q["steps"],trace=sha(d/"trace.npz"),
                commands=r.digest(z["actions"][:m.RETURN]))
        rows.append(dict(context=x,donors=donors,eligible=all(q["steps"]>=m.RETURN for q in donors.values())))
    c=dict(status="frozen_common_probe_eligibility",source=sha(Path(__file__)),
        parent=sha(out/"contract.json"),oracle_source=sha(Path(design.__file__)),arms=[list(a) for a in ARMS],rows=rows)
    if dest.exists():check(read(dest)==c,"History probe contract changed")
    else:write(dest,c)
    return c

def challenge(row,name,arm):
    target,history,retain=arm
    return dict(arm="history_probe",probe_order=history,retain=retain,
        commands_sha256=row["donors"][name]["commands"])

def directory(root,name,row,arm):
    return root/"probe"/name/key(row["context"])/f"{arm[0]}-{arm[1]}-{int(arm[2])}"

def verify(root,name,row,arm):
    x=row["context"];d=directory(root,name,row,arm)
    return r.verify(d,name,x["suite"],x["task"],x["start"],arm[0],False,
        variant=x["variant"],challenge=challenge(row,name,arm))

def run(root,spec,c,name,suite,max_new):
    loaded=r.load(name,suite,prepare_assets=spec["version"]==17);n=0
    for row in c["rows"]:
        x=row["context"]
        if not row["eligible"] or x["suite"]!=suite:continue
        _,z=p.verify(root,name,x,("live","CC","CC"));commands=z["actions"][:m.RETURN]
        check(r.digest(commands)==row["donors"][name]["commands"],"Donor changed")
        for arm in ARMS:
            d=directory(root,name,row,arm)
            if (d/"complete.json").exists():verify(root,name,row,arm);continue
            if d.exists():d.rename(d.with_name(d.name+"-incomplete-"+str(time.time_ns())))
            r.episode(name,suite,x["task"],x["start"],arm[0],False,loaded,d,
                variant=x["variant"],challenge=challenge(row,name,arm),probe=commands)
            verify(root,name,row,arm);n+=1
            if max_new and n>=max_new:return

def contrasts(records):
    if set(records)!=set(ARMS):raise ValueError("Incomplete history arms")
    y={a:int(q["success"]) for a,q in records.items()}
    correct=lambda t,b:y[t,t,b]
    swapped=lambda t,b:y[t,ORDERS[1-ORDERS.index(t)],b]
    return dict(correct_retained=sum(correct(t,True) for t in ORDERS)/2,
        swapped_retained=sum(swapped(t,True) for t in ORDERS)/2,
        correct_minus_swapped_retained=sum(correct(t,True)-swapped(t,True) for t in ORDERS)/2,
        correct_minus_swapped_reset=sum(correct(t,False)-swapped(t,False) for t in ORDERS)/2,
        history_content_specific_retention=sum((correct(t,True)-swapped(t,True))-
            (correct(t,False)-swapped(t,False)) for t in ORDERS)/2)

def matched(root,name,row):
    import numpy as np
    x=row["context"];rec={};traces={};histories={}
    _,donor=p.verify(root,name,x,("live","CC","CC"))
    parent,base,_=p.matched(root,name,x)
    for arm in ARMS:
        rec[arm],traces[arm]=verify(root,name,row,arm)
        d=directory(root,name,row,arm);q=rec[arm];z=traces[arm]
        with np.load(d/"probe.npz",allow_pickle=False) as h:
            histories[arm]={k:h[k].copy() for k in ("commands","states","observation_hash","shadow")}
        np.testing.assert_array_equal(histories[arm]["commands"],donor["actions"][:q["probe"]["steps"]])
        for k in ("states","observation_hash","first_rgb"):
            a=z[k] if k=="first_rgb" else z[k][0]
            b=base["live","CC","CC"][k] if k=="first_rgb" else base["live","CC","CC"][k][0]
            np.testing.assert_array_equal(a,b)
        if not arm[2]:
            # Clearing runtime and re-seeding must reproduce the original live
            # target run exactly. This is an independent executable control.
            for k in ("actions","states","observation_hash","eef"):
                np.testing.assert_array_equal(z[k],base["live",arm[0],arm[0]][k])
            check(q["success"]==parent["live",arm[0],arm[0]]["success"],"Cleared probe changed native result")
    for history in ORDERS:
        reference=histories[ORDERS[0],history,False]
        for target,retain in itertools.product(ORDERS,(False,True)):
            for k in reference:np.testing.assert_array_equal(reference[k],histories[target,history,retain][k])
    # Retrospective oracle over the finite action menu.
    # Both worlds have a successful trace but no single trace covers both.
    table=[[int(parent["replay",s,t]["success"]) for t in ORDERS] for s in p.ORDERS]
    oracle=design.finite_memory_oracle(table)
    h0=histories[ORDERS[0],ORDERS[0],False]["observation_hash"]
    h1=histories[ORDERS[0],ORDERS[1],False]["observation_hash"]
    full=all(q["probe"]["steps"]==m.RETURN for q in rec.values())
    distinct=not np.array_equal(h0,h1)
    return rec,traces,dict(**contrasts(rec),finite_menu_conflict=oracle["necessary_for_perfect_menu_success"],
        finite_menu_oracle=oracle,trace_worlds=list(ORDERS),trace_donors=list(p.ORDERS),
        distinct_observed_history=distinct,full_probe=full,trace_menu=table)

def audit(root,out,spec,c):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    eligible=[q for q in c["rows"] if q["eligible"]]
    result={};figures=out/"history-probe-figures";figures.mkdir(exist_ok=True)
    for name in spec["models"]:
        rows=[];groups={}
        for row in eligible:
            x=row["context"];rec,_,v=matched(root,name,row)
            rows.append(dict(context=x,metrics=v,arms=[dict(arm=list(a),receipt=rec[a]) for a in ARMS]))
            for k in ("correct_minus_swapped_retained","correct_minus_swapped_reset","history_content_specific_retention"):
                groups.setdefault(k,{}).setdefault(x["suite"],{}).setdefault(x["cluster"],[]).append(v[k])
            if row==next(q for q in eligible if q["context"]["suite"]==x["suite"]):
                fig,axs=plt.subplots(2,4,figsize=(14,7))
                for ax,a in zip(axs.flat,ARMS):
                    with Image.open(directory(root,name,row,a)/"start-end.png") as im:ax.imshow(im)
                    ax.set_title(f"Target {a[0]} | prior {a[1]} | {'keep' if a[2] else 'clear'}\n{'success' if rec[a]['success'] else 'failure'}",fontsize=9);ax.axis("off")
                fig.tight_layout();fig.savefig(figures/f"{name}-{x['suite']}.png",dpi=160);plt.close(fig)
        diagnostic=[v for v in rows if all(v["metrics"][k] for k in ("finite_menu_conflict","distinct_observed_history","full_probe"))]
        result[name]=dict(contexts=len(rows),episodes=len(rows)*len(ARMS),rows=rows,
            finite_menu_diagnostic_contexts=len(diagnostic),
            diagnostic_mean=float(np.mean([v["metrics"]["history_content_specific_retention"] for v in diagnostic])) if diagnostic else None,
            contrasts={k:m.bootstrap_task_macro(v) for k,v in groups.items()})
    write(out/"history-probe-audit.json",dict(status="audited_native_history_probe" if eligible else "no_common_eligible_contexts",
        contract_sha256=sha(out/"history-probe-contract.json"),assigned_contexts=len(c["rows"]),eligible_contexts=len(eligible),
        results=result,limits="Eligibility depends on all six nominal trace lengths; report excluded contexts. Query input alias verified, prelude uses donor commands with shadow inference. Runtime state includes queued actions, processors and caches; not selective episodic memory. Finite-menu conflict and distinct history are retrospective descriptive diagnostics, not necessary memory for arbitrary feedback or a proof of unseen physical generalization. No new hardware outcomes."))
    print("Common eligible contexts:",len(eligible),"of",len(c["rows"]))

def publish(root,out,spec,c,name,suite):
    import os
    import shutil
    import zipfile
    files=[]
    for row in c["rows"]:
        if not row["eligible"] or row["context"]["suite"]!=suite:continue
        rec,_,_=matched(root,name,row)
        for a,q in rec.items():
            d=directory(root,name,row,a);files.extend(d/f for f in (*q["files"],"complete.json"))
    dest=out/f"{name}-{suite}-history-probe.zip"
    check(shutil.disk_usage(out).free>sum(p.stat().st_size for p in files)+2**27,"Output quota")
    temp=dest.with_suffix(".partial")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
        for f in files:z.write(f,f.relative_to(root))
        for f in ("contract.json","history-probe-contract.json"):z.write(out/f,f)
        z.write(r.OUT/"model-locks"/f"{name}-{suite}.json","model-lock.json")
    with zipfile.ZipFile(temp) as z:check(z.testzip() is None,"ZIP CRC")
    os.replace(temp,dest);write(dest.with_suffix(".json"),dict(bytes=dest.stat().st_size,sha256=sha(dest),files=len(files)))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("run","audit","publish"))
    parser.add_argument("--version",type=int,choices=(17,18),required=True)
    parser.add_argument("--profile",choices=p.PROFILES,default="pilot")
    parser.add_argument("--model",choices=r.MODELS);parser.add_argument("--suite",choices=r.SUITES)
    parser.add_argument("--max-new",type=int,default=0)
    a=parser.parse_args()
    if a.max_new<0:parser.error("Negative budget")
    root,out,spec=p.configure(a.version,a.profile);c=contract(root,out,spec)
    if a.stage=="audit":audit(root,out,spec,c);return
    if not a.model or not a.suite or a.suite not in {x["suite"] for x in spec["contexts"]}:parser.error("Model/suite required")
    if a.stage=="run":run(root,spec,c,a.model,a.suite,a.max_new)
    else:publish(root,out,spec,c,a.model,a.suite)

if __name__=="__main__":main()
