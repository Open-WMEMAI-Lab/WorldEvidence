"""Recompute metrics from saved records."""
import argparse
import hashlib
import io
import json
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np

from scripts.evidence_intake_78 import sources
from worldevidence import sequential_v13 as s, aloha_v15 as v15


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def read(z,n):
    require(z.namelist().count(n)==1,"Missing or duplicate "+n)
    return json.loads(z.read(n))


def same(a,b,path="root"):
    if isinstance(a,dict):
        require(isinstance(b,dict) and a.keys()==b.keys(),"Different keys "+path)
        for k in a:same(a[k],b[k],path+"/"+k)
    elif isinstance(a,list):
        require(isinstance(b,list) and len(a)==len(b),"Different list "+path)
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,path+"/"+str(i))
    elif isinstance(a,bool) or isinstance(b,bool):
        require(type(a)==type(b) and a==b,"Different flag "+path)
    elif isinstance(a,int) and isinstance(b,int):
        require(a==b,"Different integer "+path)
    elif isinstance(a,(float,int)):
        require(isinstance(b,(float,int)),"Different numeric type "+path)
        np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10,err_msg=path)
    else:require(a==b,"Different value "+path)


def exact_source(entries,identity):
    for e in entries:
        if e.size==identity["bytes"] and e.digest()==identity["sha256"]:
            return e
    raise RuntimeError("Exact original archive unavailable: "+str(identity))


def check_zip(z):
    require(len(z.namelist())==len(set(z.namelist())) and z.testzip() is None,"Archive integrity failure")


def extract(z,dest):
    check_zip(z)
    for info in z.infolist():
        p=PurePosixPath(info.filename)
        require(p.parts and not p.is_absolute() and ".." not in p.parts and
                "\\" not in info.filename and not stat.S_ISLNK(info.external_attr>>16),"Unsafe member")
    z.extractall(dest)


def replay_v14(z):
    check_zip(z)
    contract=read(z,"contract.json")
    cp=hashlib.sha256(z.read("contract.json")).hexdigest()
    require(contract["protocol"]=="matched-history-action-ranking-v14" and
            contract["candidates"]==8 and contract["contexts"]==16 and
            contract["block"]==56 and contract["support_penalty"]==.15 and
            contract["tie"]==1e-8,"Unexpected frozen V14 protocol")
    done=read(z,"complete.json")
    require(done["contract_sha"]==cp and done["contexts"]==96 and done["branches"]==768,"Incomplete V14")
    audit=read(z,"audit.json")
    require(audit["status"]=="v14_matched_history_trace_audit" and len(audit["rows"])==96,"Missing V14 audit")
    lookup={(r["task"],r["split"],r["seed"]):r for r in audit["rows"]}
    require(len(lookup)==96,"Duplicate context")
    results={};row_count=0
    for ti,task in enumerate(("FetchPush-v4","FetchSlide-v4")):
        results[task]={}
        for si,split in enumerate(("id","joint","joint_delay")):
            rows=[]
            for seed in range(4100000+10000*ti+1000*si,4100000+10000*ti+1000*si+16):
                stem=f"{task}/{split}/{seed}"
                payload=z.read(stem+".npz");receipt=read(z,stem+".json")
                require(receipt["contract_sha"]==cp and receipt["sha256"]==hashlib.sha256(payload).hexdigest(),"Changed V14 trace")
                r=lookup[(task,split,seed)]
                same(r,receipt["metrics"])
                with np.load(io.BytesIO(payload),allow_pickle=False) as a:
                    raw,obs=a["raw"],a["measured"]
                    require(raw.shape==obs.shape==(8,113,25),"Wrong trace shape")
                    for key,n in (("raw",57),("measured",57),("commands",56),("actions",56),("states",2)):
                        q=a[key][:,:n]
                        np.testing.assert_array_equal(q,np.broadcast_to(q[0],q.shape))
                    for key in ("goal","goals","prefix","plans","params","center","size","first"):
                        q=a[key]
                        np.testing.assert_array_equal(q,np.broadcast_to(q[0],q.shape))
                    goal=a["goal"][0]
                    distance=np.linalg.norm(raw[:,-1,3:5]-goal,axis=1)
                    support=a["support"].astype(bool)
                    # The recorded contact and table-support geometry define this proxy.
                    support_rebuilt=a["contacts"][:,1]&np.all(np.abs(raw[:,-1,3:5]-a["center"])<=a["size"],axis=1)
                    np.testing.assert_array_equal(support,support_rebuilt)
                    realized=distance+.15*(1-support.astype(float))
                    pred=np.array(r["predicted_cost"])
                    require(pred.shape==(8,) and np.isfinite(pred).all(),"Invalid saved forecast scores")
                    ix=int(np.argmin(pred));oracle=int(np.argmin(realized))
                    ii,jj=np.triu_indices(8,1)
                    actual=realized[ii]-realized[jj];estimated=pred[ii]-pred[jj]
                    valid=np.abs(actual)>1e-8
                    credit=np.where(np.abs(estimated)<=1e-8,.5,(actual*estimated>0).astype(float))
                    perm=s.rng(seed,77201).permutation(8)
                    perm_ix=int(np.argmin(pred[perm]))
                    rebuilt=dict(realized_cost=realized.tolist(),greedy_index=ix,oracle_index=oracle,
                        greedy_cost=float(realized[ix]),reactive_cost=float(realized[0]),
                        noop_cost=float(realized[1]),random_candidate_mean_cost=float(realized[2:].mean()),
                        permuted_score_cost=float(realized[perm_ix]),
                        greedy_regret=float(realized[ix]-realized[oracle]),
                        reactive_regret=float(realized[0]-realized[oracle]),
                        concordant_credit=float(credit[valid].sum()),comparable_pairs=int(valid.sum()),
                        greedy_success=bool(support[ix] and distance[ix]<=.035),
                        oracle_success=bool(np.any(support&(distance<=.035))))
                    same(rebuilt,{k:r[k] for k in rebuilt})
                rows.append(rebuilt);row_count+=1
            delta=np.array([r["greedy_cost"]-r["reactive_cost"] for r in rows])
            b=s.rng(4100000,881).integers(0,len(rows),(10000,len(rows)))
            pairs=sum(r["comparable_pairs"] for r in rows)
            g=dict(contexts=len(rows),greedy_minus_reactive=float(delta.mean()),
                paired_bootstrap_95=np.quantile(delta[b].mean(1),[.025,.975]).tolist(),
                mean_greedy_regret=float(np.mean([r["greedy_regret"] for r in rows])),
                mean_reactive_regret=float(np.mean([r["reactive_regret"] for r in rows])),
                mean_greedy_minus_permuted=float(np.mean([r["greedy_cost"]-r["permuted_score_cost"] for r in rows])),
                concordance=sum(r["concordant_credit"] for r in rows)/pairs if pairs else None,
                comparable_pairs=pairs,greedy_success=float(np.mean([r["greedy_success"] for r in rows])),
                oracle_success=float(np.mean([r["oracle_success"] for r in rows])))
            same(g,audit["groups"][task][split])
            results[task][split]=g
    primary=float(np.mean([g["joint_delay"]["greedy_minus_reactive"] for g in results.values()]))
    same(primary,audit["primary"])
    return dict(status="saved_trace_outcomes_replayed",contexts=row_count,branches=row_count*8,
                primary=primary,groups=results,
                limits="Saved predicted scores used; V13 fitted model inference and independent simulator re-execution are NOT verified by this replay.")


def replay_v15(z,scratch):
    with tempfile.TemporaryDirectory(dir=scratch,prefix="v15-replay-") as tmp:
        root=Path(tmp);extract(z,root)
        original=v15.read(root/"results/audit.json")
        inventory=v15.read(root/"source-inventory.json")
        for name,digest in inventory["metadata_sha256"].items():
            require(v15.sha(root/"publisher-meta"/Path(name).name)==digest,"Publisher metadata hash mismatch")
        # Original scientific audit re-executed on preserved coefficients/features.
        v15.audit(root)
        replay=v15.read(root/"results/audit.json")
        same(replay,original)
        c,rows=v15.load(root);test=c["split"]["test"]
        metrics=v15.read(root/"results/summary.json")
        count=0; contrasts={}
        for h in (25,100,250):
            for view in ("high","wrist","stale_wrist"):
                with np.load(root/"results"/f"h{h}-{view}.npz",allow_pickle=False) as a:
                    ep=a["episode"];actual=a["actual"]
                    require(sorted(np.unique(ep).tolist())==sorted(test),"Wrong test episodes")
                    arms={k[5:]:a[k] for k in a.files if k.startswith("pred_")}
                    require(len(arms)==8,"Wrong arm count")
                    vals={}
                    for name,pred in arms.items():
                        err=np.sqrt(np.mean((actual-pred)**2,axis=1))
                        per=np.array([err[ep==i].mean() for i in sorted(test)])
                        q=dict(mean=float(per.mean()),episodes=len(per),p95_window=float(np.quantile(err,.95)))
                        same(q,metrics[str(h)][view][name])
                        vals[name]=per;count+=len(err)
                    if h==250 and view!="high":
                        contrasts[view]={name:float(np.mean(vals["local"]-vals[name])) for name in ("action","blind","global_mix")}
        require(count==original["prediction_rows"],"Prediction row count mismatch")
        media=v15.read(root/"media/manifest.json")
        for r in media["records"]:
            for k in ("image","video"):
                require(PurePosixPath(r[k]).name==r[k] and v15.sha(root/"media"/r[k])==r[k+"_sha"],"Media hash mismatch")
        return dict(status="saved_coefficients_and_metrics_replayed",prediction_rows=count,
                    heldout_episodes=len(test),media_records=len(media["records"]),
                    primary_descriptive_pass=original["primary_descriptive_pass"],contrasts=contrasts,metrics=metrics,
                    limits="Original audit re-executed plus direct metric arithmetic. No raw-video redownload, DINOv2 re-encoding, new training, or physical execution.")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,action="append",required=True)
    p.add_argument("--intake",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scratch",type=Path,default=Path("/tmp"))
    a=p.parse_args()
    a.scratch.mkdir(parents=True,exist_ok=True)
    intake=json.loads(a.intake.read_text());entries,warnings=sources(a.root)
    report=dict(status="partial_version_replay",intake_sha256=v15.sha(a.intake),scan_warnings=warnings,versions={},
        limits="This cell replays V14 saved outcome arithmetic and V15 saved coefficients; V12/V13 pending original archive intake.")
    for version,fn in (("v14",replay_v14),("v15",lambda z:replay_v15(z,a.scratch))):
        try:
            name=f"worldevidence-{version}-results.zip"
            ident=intake["versions"][version]["expected"][name]
            src=exact_source(entries,ident)
            with src.archive(a.scratch) as z:result=fn(z)
            result["source_sha256"]=ident["sha256"]
            report["versions"][version]=result
        except (RuntimeError,AssertionError,OSError,ValueError,KeyError,TypeError) as e:
            report["versions"][version]=dict(status="replay_incomplete",error=str(e))
        print(version,report["versions"][version]["status"],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=a.out.with_suffix(".tmp");temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");os.replace(temp,a.out)
    print("Replay report:",a.out,flush=True)
    return int(any(x["status"]=="replay_incomplete" for x in report["versions"].values()))


if __name__=="__main__":
    raise SystemExit(main())
