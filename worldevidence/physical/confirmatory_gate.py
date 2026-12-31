"""Register acquisition clusters from source records before evaluating the confirmatory panel. Verify hashes and split integrity; retain pilot and confirmatory outputs separately."""
import argparse
from pathlib import Path
from worldevidence import physical_confirmatory as stat
from worldevidence import physical_four_planning as run

def paths():
    return run.OUT/"five-embodiment",run.OUT/"five-embodiment"/"confirmatory-registration.json"
require,read,write,sha=run.require,run.read,run.write,run.sha


def preflight(manifest, joint):
    q=read(manifest)
    require(set(q)=={"domains","sampling_description","pretraining_overlap_description"},"Unexpected registration fields")
    require(isinstance(q["sampling_description"],str) and q["sampling_description"].strip() and
            isinstance(q["pretraining_overlap_description"],str) and q["pretraining_overlap_description"].strip(),
            "Document actual sampling and pretraining overlap")
    require(set(q["domains"])==set(stat.DOMAINS),"Missing target domain")
    nmin=stat.required_clusters(joint=joint)
    checks={};splits={}
    for d in stat.DOMAINS:
        c,p=run.corpus(d)
        m=q["domains"][d]
        require(set(m)=={"episode_clusters","source_files","independence_basis"},"Missing provenance")
        mapping=m["episode_clusters"]
        spec=c["cohort_design"]
        catalog=read(Path(spec["catalog"]))["eligible_episode_clusters"]
        require(spec["ntest"]==nmin and mapping=={e:catalog[e] for e in c["records"]},"Wrong registered cluster mapping or power target")
        require(set(mapping)==set(c["records"]),"Cluster metadata must cover donor, calibration and test")
        require(all(isinstance(v,str) and v.strip() for v in mapping.values()),"Invalid cluster IDs")
        require(isinstance(m["independence_basis"],str) and m["independence_basis"].strip() and m["source_files"],
                "Document independent acquisition units")
        for file,digest in m["source_files"].items():
            f=Path(file).resolve()
            require(f.is_relative_to(Path("/tmp")) and f.is_file() and sha(f)==digest,
                    "Acquisition provenance file missing or changed")
        donors={mapping[e] for e in c["split"]["donor"]}
        calibration={mapping[e] for e in c["split"]["calibration"]}
        tests={mapping[e] for e in c["split"]["test"]}
        require(not (donors&calibration or donors&tests or calibration&tests),"Acquisition-cluster leakage")
        checks[d]=dict(episodes=len(c["split"]["test"]),clusters=len(tests),required=nmin,passes=len(tests)>=nmin)
        splits[d]=dict(corpus_sha256=sha(p),episode_clusters=mapping,source_files=m["source_files"],
                       independence_basis=m["independence_basis"])
    return dict(design=stat.design(),joint=joint,manifest_sha256=sha(manifest),sources=run.sources(),
                registration_source_sha256=sha(Path(__file__)),splits=splits,checks=checks,
                sampling_description=q["sampling_description"],pretraining_overlap_description=q["pretraining_overlap_description"],
                limits="Source-file integrity is checked; independence and external validity remain scientific assumptions.")


def register(manifest,joint):
    OUT,LOCK=paths()
    q=preflight(manifest,joint)
    q["manifest_path"]=str(manifest.resolve())
    require(all(v["passes"] for v in q["checks"].values()),
            "Insufficient independent clusters for registered power: "+str(q["checks"]))
    # No target outcomes may already exist in the registered output directories.
    for d in stat.DOMAINS:
        for m in stat.MODELS:
            require(not list((run.OUT/d/m/"test").glob("*.json")),"Target outcomes already exist; use new untouched cohort")
    if LOCK.exists():require(read(LOCK)==q,"Registration changed")
    else:write(LOCK,q)


def checked_lock(manifest=None):
    _,LOCK=paths()
    lock=read(LOCK)
    manifest=Path(lock["manifest_path"]) if manifest is None else manifest
    q=preflight(manifest,lock["joint"]);q["manifest_path"]=str(manifest.resolve())
    require(q==lock,"Registration changed")
    return lock


def infer(manifest):
    OUT,LOCK=paths()
    lock=checked_lock(manifest)
    fixed=calibration_receipt()
    require(read(OUT/"calibration-lock.json")==fixed,"Calibration receipt changed")
    run.audit(run.FIVE_DOMAINS)
    require(all(v["passes"] for v in lock["checks"].values()),"Power gate failed")
    audit=read(OUT/"audit.json")
    require(audit["status"]=="complete_matched_recorded_motion_retrieval","No complete audited native outcomes")
    results=audit["results"]
    require(set(results)==set(stat.DOMAINS),"Missing domains")
    report={}
    for d in stat.DOMAINS:
        c,_=run.corpus(d)
        mapping={e:lock["splits"][d]["episode_clusters"][e] for e in c["split"]["test"]}
        report[d]={}
        for m in stat.MODELS:
            source=stat.SOURCE[d]
            chosen=fixed["choices"][d][m]
            require(run.metric.choose(results[source][m]["clean"]["calibration"])[0]==chosen,"Source schedule changed")
            values={e:{} for e in mapping}
            for s in stat.SHIFTS:
                rows=results[d][m][s]["test"]
                require([r["episode"] for r in rows]==c["split"]["test"],"Wrong paired test cohort")
                for row in rows:
                    values[row["episode"]][s]=row["uniform"]["rank_regret"]-row[chosen]["rank_regret"]
            cluster=stat.aggregate(values,mapping)
            score=stat.contrast(cluster.values())
            require(score["joint_count_gate"] if lock["joint"] else score["per_claim_count_gate"],"Cluster count changed")
            report[d][m]=dict(source=source,schedule=chosen,cluster_differences=cluster,**score)
    write(OUT/"confirmatory-analysis.json",dict(status="conditional_cluster_inference",
        registration_sha256=sha(LOCK),audit_sha256=sha(OUT/"audit.json"),results=report,
        limits="Conditional on the documented independent-cluster sampling assumptions; not verified hardware performance or first-ever priority."))


def calibration_receipt():
    hashes={};choices={d:{} for d in stat.DOMAINS}
    for d in stat.DOMAINS:
        c,cp=run.corpus(d);donors,dc,actions,raw=run.bank(d,c)
        for m in stat.MODELS:
            path=run.OUT/d/m/"contract.json";spec=read(path)
            require(spec==run.contract(m,d,cp,donors,actions,spec["model_lock"]),"Invalid calibration contract")
            hashes[str(path)]=sha(path)
            rows=[]
            for i,e in enumerate(c["split"]["calibration"]):
                p=run.OUT/d/m/"calibration"/f"{i:03d}-clean.json"
                row=run.check_receipt(p,path,e,"clean")
                clip=run.data.clip(d,c,e)
                frames,_=run.observation(d,e,clip,"clean",donors,dc)
                require(row["delivered"]=={str(t):run.base.array_hash(v.numpy()) for t,v in frames.items()},"Calibration image mismatch")
                truth,prior=run.metric.truth(actions,clip["actions"][run.Q:run.Q+run.H],d,raw,clip["raw_state"][run.Q:run.Q+run.H+1])
                rows.append(run.metric.result(row["cost"],truth,prior))
                hashes[str(p)]=sha(p)
            for target,source in stat.SOURCE.items():
                if source==d:choices[target][m]=run.metric.choose(rows)[0]
    require(all(set(v)==set(stat.MODELS) for v in choices.values()),"Missing source schedules")
    return dict(choices=choices,hashes=hashes)


def freeze_calibration():
    checked_lock()
    OUT,_=paths()
    for d in stat.DOMAINS:
        for m in stat.MODELS:
            require(not list((run.OUT/d/m/"test").glob("*.json")),"Test receipts predate source freeze")
    q=calibration_receipt();p=OUT/"calibration-lock.json"
    if p.exists():require(read(p)==q,"Calibration changed")
    else:write(p,q)


def authorize(split):
    checked_lock()
    OUT,_=paths()
    require(split in ("calibration","test"),"Explicit confirmatory split required")
    if split=="calibration":
        require(not (OUT/"calibration-lock.json").exists(),"Calibration already frozen")
    else:
        require(read(OUT/"calibration-lock.json")==calibration_receipt(),"Source calibration not frozen or changed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("preflight","register","freeze-calibration","infer"))
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--joint",action="store_true")
    a=p.parse_args()
    run.configure_confirmatory()
    if a.stage=="preflight":
        q=preflight(a.manifest,a.joint)
        print(q["checks"])
    elif a.stage=="register":register(a.manifest,a.joint)
    elif a.stage=="freeze-calibration":freeze_calibration()
    else:infer(a.manifest)


if __name__=="__main__":main()
