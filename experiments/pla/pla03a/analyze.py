"""Analyze paired outcomes using contexts as the independent sampling units."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np

def bootstrap(d,seed=303904,n=4000):
    d=np.asarray(d,dtype=float);r=np.random.default_rng(seed);v=d[r.integers(0,len(d),(n,len(d)))].mean(1)
    return dict(mean=float(d.mean()),ci95=np.quantile(v,[.025,.975]).tolist(),n_contexts=len(d))
def group(rows,arm,metric,branches=("R","D")):
    ctx=sorted({int(r["context"]) for r in rows});out=[]
    for i in ctx:
        rr=[r for r in rows if int(r["context"])==i and r["arm"]==arm and r["branch"] in branches]
        assert len(rr)==len(branches)
        out.append(np.mean([float(r[metric]) for r in rr]))
    return np.asarray(out)
def analyze(root):
    out={}
    for split in ("dev","test"):
        rows=list(csv.DictReader((root/f"{split}_metrics.csv").open()))
        arms=list(dict.fromkeys(r["arm"] for r in rows));N=len({r["context"] for r in rows})
        assert len(rows)==N*2*len(arms)
        out[split]={"n_contexts":N,"metrics":{},"contrasts":[]}
        for m in arms:
            summary={}
            for key in ("latent_mse_current_encoder","latent_mse_fixed_reference","top1_retrieval","decision_regret","wall_s"):
                if key=="latent_mse_fixed_reference" and m=="default_encoder_current":continue
                summary[key]=float(group(rows,m,key).mean())
                for b in ("R","D"):
                    summary[key+"_"+b]=float(group(rows,m,key,(b,)).mean())
            out[split]["metrics"][m]=summary
        for l,r in (("current","history_replay"),("crossed_history","history_replay"),("frozen","current"),("three_step_current","persistent_weights")):
            for branches in (("R","D"),("R",),("D",)):
                d=group(rows,l,"latent_mse_fixed_reference",branches)-group(rows,r,"latent_mse_fixed_reference",branches)
                out[split]["contrasts"].append(dict(metric="fixed_reference_latent_mse",contrast=f"{l} minus {r}",branches=list(branches),**bootstrap(d)))
        z=np.load(root/f"{split}_native_evidence.npz",allow_pickle=False)
        physical=[]
        for i in range(N):
            r=z[f"c{i}_R_states"];d=z[f"c{i}_D_states"]
            # Reset state equality, candidate state divergence, and block translation contrast.
            np.testing.assert_allclose(r[:,0],d[:,0],rtol=0,atol=1e-5)
            xy=np.linalg.norm(r[:,-1,2:4]-d[:,-1,2:4],axis=-1)
            physical.append({"context":i,"mean_branch_block_endpoint_difference_px":float(xy.mean()),"max_branch_block_endpoint_difference_px":float(xy.max())})
        out[split]["physics"]=physical
    if (root/"test_physical_readout.csv").exists():
        rows=list(csv.DictReader((root/"test_physical_readout.csv").open()))
        out["readout"]={"metrics":{},"contrasts":[]}
        for m in sorted({r["arm"] for r in rows}):
            out["readout"]["metrics"][m]={key:float(group(rows,m,key).mean()) for key in ("block_endpoint_mse_px2","block_effect_mse_px2","true_latent_endpoint_mse_px2","true_latent_effect_mse_px2")}
            for b in ("R","D"):
                out["readout"]["metrics"][m]["block_effect_mse_"+b]=float(group(rows,m,"block_effect_mse_px2",(b,)).mean())
        for l,r in (("current","history_replay"),("crossed_history","history_replay"),("frozen","current"),("three_step_current","persistent_weights")):
            for bs in (("R","D"),("R",),("D",)):
                d=group(rows,l,"block_effect_mse_px2",bs)-group(rows,r,"block_effect_mse_px2",bs)
                out["readout"]["contrasts"].append(dict(contrast=f"{l} minus {r}",branches=list(bs),**bootstrap(d)))
    # Old native evidence; one seed, exact target semantic match in audit. Descriptive paired statistics.
    if (root/"historical_audit.json").exists() and (root/"historical_episodes.csv").exists():
        historical=json.loads((root/"historical_audit.json").read_text());e=list(csv.DictReader((root/"historical_episodes.csv").open()))
        sh=[x["target_semantic_sha256"] for x in historical];paired_verified=sh[0] is not None and len(set(sh))==1
        assert paired_verified
        hist={}
        for m in {r["arm"] for r in e}:
            rr=sorted([r for r in e if r["arm"]==m],key=lambda r:int(r["episode"]));assert len(rr)==50
            hist[m]=np.array([int(r["success"]) for r in rr])
        out["historical"]={"semantic_target_match":paired_verified,"pairs":[]}
        for l,r in (("optta_rho0_predictor_only","frozen_optta"),("optta_native_reported","optta_rho0_predictor_only"),("historical_candidate_rho0","optta_rho0_predictor_only"),("historical_candidate_range","optta_native_reported")):
            diff=hist[l]-hist[r];out["historical"]["pairs"].append(dict(contrast=f"{l} minus {r}",win=int((diff>0).sum()),loss=int((diff<0).sum()),tie=int((diff==0).sum()),**bootstrap(diff*100)))
    (root/"analysis.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"test":out["test"]["metrics"],"primary":out["test"]["contrasts"][0],"readout":out.get("readout"),"historical":out.get("historical")},indent=2))
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);a=p.parse_args();analyze(a.root)
