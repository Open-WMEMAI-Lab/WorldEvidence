"""Independently verify the arithmetic and consistency of recorded physics data."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",type=Path,required=True)
    args=ap.parse_args(); root=args.data
    m=json.loads((root/"manifest.json").read_text()); done=json.loads((root/"complete.json").read_text())
    if sha(root/"manifest.json")!=done["manifest_sha"]: raise RuntimeError("Manifest mismatch")
    total=0; checks=0; contacts=0; friction_count=0; report={}
    for split,(start,count,_) in m["design"].items():
        support=[]; active=[]; maxmotion=[]
        for seed in range(start,start+count):
            p=root/split/f"{seed}.npz"; r=json.loads(p.with_suffix(".json").read_text())
            if sha(p)!=r["sha256"]: raise RuntimeError(f"Hash mismatch: {p}")
            with np.load(p,allow_pickle=False) as d:
                q,a,raw=d["q"],d["a"],d["raw"]
                W=len(m["worlds"][split]); P=len(m["plans"]); H=m["horizon"]
                assert q.shape==raw.shape==(W,P,H+1,6) and a.shape==(W,P,H,4)
                assert np.isfinite(raw).all() and np.isfinite(a).all() and np.abs(a).max()<=1.
                np.testing.assert_array_equal(q,np.rint(raw/.002).astype(np.int32))
                assert np.all(q[:,:,0]==q[0,0,0])
                np.testing.assert_array_equal(d["params"],m["worlds"][split])
                for w in range(W):
                    cf=d["friction"][w]; f=cf[np.isfinite(cf)]
                    if not len(f): raise RuntimeError("No measured table contact in world")
                    np.testing.assert_allclose(f,d["params"][w,1],atol=1e-6)
                    friction_count+=len(f)
                goals=q[0,0,0,3:5]*.002+np.asarray(m["offsets"])
                np.testing.assert_allclose(goals,d["goals"],atol=1e-12)
                xyz=raw[:,:,-1,3:6]
                ok=(d["table"][:,:,-1]>0)&np.all(np.abs(xyz[:,:,:2]-d["table_center"][:2])<=d["table_size"][:2],axis=-1)
                np.testing.assert_array_equal(ok,d["supported"])
                dist=np.linalg.norm(xyz[:,:,None,:2]-goals,axis=-1)
                util=np.maximum(0,1-dist/.20)*ok[...,None]
                succ=((dist<=.03)&ok[...,None]).astype(float)
                np.testing.assert_allclose(util,d["utility"],atol=1e-12)
                np.testing.assert_array_equal(succ,d["success"])
                for i,pidx in enumerate(m["probes"]):
                    for j,k in enumerate(m["budgets"]):
                        groups={}
                        for w in range(W):
                            key=(q[w,pidx,:k+1].tobytes(),np.where(a[w,pidx,:k]==0,0.,a[w,pidx,:k]).tobytes())
                            groups.setdefault(key,[]).append(w)
                        assert len(groups)==d["classes"][i,j]
                        for l,u in enumerate((util,succ)):
                            v=u.max(1).mean(0)
                            b=sum(len(g)/W*u[g].mean(0).max(0) for g in groups.values())
                            np.testing.assert_allclose([v,b,v-b],d["oracle"][i,j,l],atol=1e-12)
                            checks+=len(goals)
                support.append(float(ok.mean())); active.append(int((d["robot"].sum(-1)>0).sum()))
                maxmotion.append(float(np.linalg.norm(xyz-raw[:,:,0,3:6],axis=-1).max()))
                contacts+=int(d["robot"].sum()); total+=W*P*H
        report[split]=dict(contexts=count,support=float(np.mean(support)),contact_rollouts=sum(active),
                           min_context_max_displacement_m=min(maxmotion))
    result=dict(status="recorded_data_audit_passed",contexts=sum(v["contexts"] for v in report.values()),
                stored_transitions=total,oracle_goal_evaluations=checks,robot_contact_pairs=contacts,
                effective_friction_samples=friction_count,splits=report)
    assert result["contexts"]==done["contexts"]
    (root/"audit.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
