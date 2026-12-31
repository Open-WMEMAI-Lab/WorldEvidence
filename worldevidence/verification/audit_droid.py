"""Recompute DROID test predictions from recorded trajectories and fitted coefficients."""
import argparse,json
from pathlib import Path
import numpy as np
from .droid_real import load,sha,split,eligibility,samples,errors,episode_errors,interval,MODES,HORIZONS,REPO,REV
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--work",type=Path,required=True);ap.add_argument("--results",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    r=a.results;c=json.loads((r/"contract.json").read_text());done=json.loads((r/"complete.json").read_text())
    for f,k in (("contract.json","contract_sha"),("summary.json","summary_sha"),("records.json","records_sha")):
        if sha(r/f)!=done[k]:raise RuntimeError("Result hash mismatch")
    rows,h,versions=load(a.work,a.work.parent/"droid-decoded-cache",True)
    if c["source_sha256"]!=h or c["repo"]!=REPO or c["revision"]!=REV or c["versions"]!=versions or done["episodes"]!=100 or done["frames"]!=sum(len(v["s"]) for v in rows):raise RuntimeError("Wrong real source")
    observed=json.loads((r/"records.json").read_text());summary=json.loads((r/"summary.json").read_text());allrows=[];groups={}
    for kind in ("episode","task_disjoint"):
        parts,excluded=split(rows,kind)
        if dict(zip(("train","validation","test"),parts),quarantined_mixed_task_episodes=excluded)!=c["splits"][kind]:raise RuntimeError("Split mismatch")
        for h in HORIZONS:
            cover={role:eligibility(rows,ids,h) for role,ids in zip(("train","validation","test"),parts)}
            if cover!=c["coverage"][kind][str(h)]:raise RuntimeError("Eligibility mismatch")
            name=f"{kind}-{h}";p=r/"groups"/(name+".json");mp=p.with_suffix(".npz");rec=json.loads(p.with_suffix(".receipt.json").read_text());g=json.loads(p.read_text())
            if rec["contract_sha"]!=sha(r/"contract.json") or rec["result_sha"]!=sha(p):raise RuntimeError("Group hash mismatch")
            ids=[cover[k]["eligible_episodes"] for k in ("train","validation","test")]
            if g["status"]=="not_estimable":
                if all(ids) or g["records"]:raise RuntimeError("Invalid exclusion")
                groups[name]=g["status"];continue
            if not all(ids) or sha(mp)!=rec["model_sha"]:raise RuntimeError("Missing model")
            train,val,test=ids
            with np.load(mp,allow_pickle=False) as z:
                scale=tuple(z[k] for k in ("state_mean","state_std","action_mean","action_std"))
                ss=np.concatenate([rows[i]["s"] for i in train]);aa=np.concatenate([rows[i]["a"] for i in train])
                for x,y in zip(scale,(ss.mean(0),np.maximum(ss.std(0),1e-6),aa.mean(0),np.maximum(aa.std(0),1e-6))):np.testing.assert_allclose(x,y,atol=1e-12,rtol=0)
                actual={}
                for mode in MODES:
                    x,y,ep=samples(rows,test,h,mode,scale);pred=np.c_[np.ones(len(x)),x]@z[mode+"_beta"]
                    actual[mode]=episode_errors(errors(pred,y),ep,test)
                    if mode=="state_action":actual["persistence"]=episode_errors(errors(np.zeros_like(y),y),ep,test)
                for mode,values in actual.items():
                    for i,v in zip(test,values):
                        allrows.append(dict(split=kind,horizon=h,mode=mode,episode=i,windows=cover["test"]["windows_by_episode"][str(i)],state_mse=float(v[0]),rgb_mse=float(v[1])))
                    for j,k in enumerate(("state_mse","rgb_mse")):
                        expected=summary[kind][str(h)]["summary"][mode][k];result=interval(values[:,j])
                        for field in result:
                            if result[field] is None:
                                if expected[field] is not None:raise RuntimeError("Unexpected interval")
                            else:np.testing.assert_allclose(result[field],expected[field],atol=1e-10,rtol=0)
            groups[name]="evaluated";print("Recomputed actual predictions:",name,flush=True)
    def key(v):return v["split"],v["horizon"],v["mode"],v["episode"]
    left={key(v):v for v in observed};right={key(v):v for v in allrows}
    if len(left)!=len(observed) or len(right)!=len(allrows) or set(left)!=set(right) or len(left)!=done["records"]:raise RuntimeError("Incomplete records")
    for k,v in right.items():
        if v["windows"]!=left[k]["windows"]:raise RuntimeError("Windows mismatch")
        np.testing.assert_allclose([v["state_mse"],v["rgb_mse"]],[left[k]["state_mse"],left[k]["rgb_mse"]],atol=1e-10,rtol=0)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(status="recorded_real_robot_predictions_recomputed",episodes=100,frames=done["frames"],records=len(allrows),groups=groups,contract_sha=done["contract_sha"],note="Recomputed test predictions using saved fits; not independent model retraining or robot intervention."),indent=2))
if __name__=="__main__":main()
