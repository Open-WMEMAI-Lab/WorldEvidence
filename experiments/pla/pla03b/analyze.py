"""Paired context analysis; complete-pair-only, independent units explicitly reported."""
import json,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent/"results";CFG=json.loads(Path(__file__).with_name("protocol.json").read_text())
def boot(x):
    a=np.asarray(x,dtype=float)
    if len(a)==0:return {"n_contexts":0,"mean":None,"ci95":None}
    r=np.random.default_rng(304199);b=a[r.integers(0,len(a),(4000,len(a)))].mean(1)
    return {"n_contexts":len(a),"mean":float(a.mean()),"ci95":np.quantile(b,[.025,.975]).tolist(),"median":float(np.median(a)),"min":float(a.min()),"max":float(a.max()),"n_positive":int((a>0).sum()),"n_negative":int((a<0).sum()),"n_zero":int((a==0).sum())}
def frac(rows,key):return float(np.mean([float(r[key]) for r in rows]))
def main():
    out={};rows=[]
    for p in sorted((ROOT/"test").rglob("result.json")):rows.append(json.loads(p.read_text()))
    expected={(seed,b,m) for seed in CFG["test_seeds"] for b in CFG["branches"] for m in list(CFG["arms"])+["action_random","action_zero"]}
    found={(r["seed"],r["branch"],r["arm"]):r for r in rows};assert len(found)==len(rows) and set(found)<=expected
    out["native"]={"expected_total_rows":len(expected),"actual_rows":len(found),"complete":set(found)==expected,"missing":[list(k) for k in sorted(expected-set(found))],"means":{},"paired":[]}
    for m in list(CFG["arms"])+["action_random","action_zero"]:
        rr=[r for r in rows if r["arm"]==m]
        if not rr:continue
        def summarize(rr):
            return {"n_rows":len(rr),"n_contexts":len({r["seed"] for r in rr}),"final_object_error_px":frac(rr,"final_object_error_px"),"native_success_pct":100*frac(rr,"native_success"),"object_success_pct":100*frac(rr,"object_success"),"mean_contact_points":frac(rr,"contacts"),"mean_object_progress_px":float(np.mean([r["initial_object_error_px"]-r["final_object_error_px"] for r in rr])),**({"mean_wall_s":frac(rr,"wall_s"),"mean_replans":frac(rr,"replans")} if "wall_s" in rr[0] else {})}
        out["native"]["means"][m]={"overall":summarize(rr)}
        for b in CFG["branches"]:
            bb=[r for r in rr if r["branch"]==b]
            if bb:out["native"]["means"][m][b]=summarize(bb)
    for l,r in [("adajepa","frozen"),("optta","adajepa"),("optta","frozen"),("proprio_only","frozen"),("visual_only","frozen"),("action_random","frozen"),("action_zero","frozen")]:
        for bs in [CFG["branches"],["stable"],["reversal"]]:
            ds=[]
            for s in CFG["test_seeds"]:
                if all((s,b,m) in found for b in bs for m in (l,r)):
                    ds.append(np.mean([found[s,b,l]["final_object_error_px"]-found[s,b,r]["final_object_error_px"] for b in bs]))
            out["native"]["paired"].append({"contrast":f"{l} minus {r}","branches":bs,**boot(ds)})
    for m in CFG["arms"]:
        d=[];recovery=[]
        for s in CFG["test_seeds"]:
            if all((s,b,m) in found for b in CFG["branches"]):
                st=found[s,"stable",m];rv=found[s,"reversal",m]
                d.append(rv["final_object_error_px"]-st["final_object_error_px"])
                seq=rv["object_error_by_replan_px"]
                if len(seq)==4:recovery.append(seq[2]-seq[3]) # after return at raw step 30
        out["native"].setdefault("branch_penalty",{})[m]=boot(d)
        out["native"].setdefault("return_progress_px",{})[m]=boot(recovery)
    out["native"]["training_loss_diagnostic"]={}
    for m in ("adajepa","optta"):
        rr=[r for r in rows if r["arm"]==m and r["replans"]>=2]
        detail=[]
        for r in rr:
            losses=[float(x[m+"/pred_loss"]) for x in r["native_records"]]
            oe=r["object_error_by_replan_px"]
            detail.append({"seed":r["seed"],"branch":r["branch"],"pred_loss_first":losses[0],"pred_loss_last":losses[-1],"object_error_first_replan":oe[0],"object_error_last_replan":oe[-1],"loss_decreased":losses[-1]<losses[0],"object_error_increased":oe[-1]>oe[0],"native_success":r["native_success"]})
        out["native"]["training_loss_diagnostic"][m]={"episodes":len(detail),"loss_decreases":sum(x["loss_decreased"] for x in detail),"loss_decreases_and_object_error_increases":sum(x["loss_decreased"] and x["object_error_increased"] for x in detail),"loss_decreases_and_no_native_success":sum(x["loss_decreased"] and not x["native_success"] for x in detail),"scope":"Training prediction loss over changing replay data, not heldout prediction error. No causal interpretation; paired within episodes.", "rows":detail}
    comparisons={}
    for l,r in [("adajepa","frozen"),("optta","adajepa"),("optta","frozen")]:
        first=[];full=[];d=[]
        for seed in CFG["test_seeds"]:
            for b in CFG["branches"]:
                p=ROOT/"test"/str(seed)/b
                if all((p/m/"evidence.npz").exists() for m in [l,r]):
                    with np.load(p/l/"evidence.npz",allow_pickle=False) as la,np.load(p/r/"evidence.npz",allow_pickle=False) as ra:
                        x,y=la["actions"],ra["actions"];first.append(bool(np.allclose(x[:10],y[:10],atol=1e-6,rtol=0)))
                        full.append(x.shape==y.shape and bool(np.allclose(x,y,atol=1e-6,rtol=0)))
                        n=min(len(x),len(y));d.append(float(np.mean(np.linalg.norm(x[:n]-y[:n],axis=-1))))
        comparisons[f"{l} vs {r}"]={"n_pairs":len(first),"first_10_actions_equal_within_1e-6":sum(first),"full_trajectory_actions_equal_within_1e-6":sum(full),"mean_action_difference_norm":float(np.mean(d)) if d else None}
    out["native"]["action_alignment"]=comparisons
    if (ROOT/"oracle"/"metrics.csv").exists():
        with (ROOT/"oracle"/"metrics.csv").open() as f:rr=list(csv.DictReader(f))
        out["oracle"]={}
        for b in CFG["branches"]:
            bb=[x for x in rr if x["branch"]==b]
            out["oracle"][b]={"n":len(bb),"mean_best_object_error_px":frac(bb,"best_object_error_px"),"mean_menu_endpoint_span_px":frac(bb,"block_endpoint_span_px"),"any_object_success_count":sum(x["any_object_success"]=="True" for x in bb),"mean_contact_candidates":frac(bb,"contact_candidates")}
    if (ROOT/"oracle_rescue"/"metrics.csv").exists():
        with (ROOT/"oracle_rescue"/"metrics.csv").open() as f:rr=list(csv.DictReader(f))
        out["oracle_rescue"]={"n_contexts":len(rr),"successful_contexts":sum(int(r["n_success"])>0 for r in rr),"successful_by_shape":{sh:sum(int(r["n_success"])>0 for r in rr if r["shape"]==sh) for sh in CFG["shapes"]},"total_scripts":sum(int(r["n"]) for r in rr),"rows":rr}
    if (ROOT/"paired_goals"/"receipt.json").exists():
        rr=json.loads((ROOT/"paired_goals"/"receipt.json").read_text());acc=[r for r in rr if r["accepted"]]
        out["paired_goal_data"]={"attempts":len(rr),"accepted":len(acc),"accepted_by_shape":{sh:sum(r["shape"]==sh for r in acc) for sh in CFG["shapes"]},"mean_translation_px":float(np.mean([r["goal_translation_px"] for r in acc])) if acc else None,"mean_pair_object_error_px":float(np.mean([r["paired_obj_diff_px"] for r in acc])) if acc else None,"rows":rr,"scope":"No learned model evaluated on this separate feasibility-qualified data."}
    if (ROOT/"memory"/"metrics.csv").exists():
        with (ROOT/"memory"/"metrics.csv").open() as f:rr=list(csv.DictReader(f))
        look={(int(r["context"]),r["branch"],r["arm"]):r for r in rr};ctx=sorted({int(r["context"]) for r in rr});arms=sorted({r["arm"] for r in rr})
        out["memory"]={"means":{m:{k:frac([r for r in rr if r["arm"]==m],k) for k in ["endpoint_mse_px2","effect_mse_px2"]} for m in arms},"paired":[]}
        for l,r in [("memory","state_only"),("memory","crossed_memory"),("state_only","action_only"),("memory","zero_displacement")]:
            for k in ["endpoint_mse_px2","effect_mse_px2"]:
                d=[np.mean([float(look[c,b,l][k])-float(look[c,b,r][k]) for b in ("A","B")]) for c in ctx]
                out["memory"]["paired"].append({"contrast":f"{l} minus {r}","metric":k,**boot(d)})
    if "memory" in out:
        out["memory"]["context_tail"]={}
        for m in arms:
            vals=[float(np.mean([float(look[c,b,m]["endpoint_mse_px2"]) for b in ("A","B")])) for c in ctx]
            worst=int(np.argmax(vals));out["memory"]["context_tail"][m]={"median_context_mse":float(np.median(vals)),"worst_context":ctx[worst],"worst_context_mse":vals[worst],"all_context_mse":vals}
    (ROOT/"analysis.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    flat=[{k:v for k,v in r.items() if k not in ["logs","native_records","object_error_by_replan_px"]} for r in rows]
    if flat:
        fields=sorted({k for r in flat for k in r})
        with (ROOT/"native_test_metrics.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    print("STATUS",len(found),"/",len(expected));print(json.dumps(out.get("memory",{}),indent=2))
    return out
if __name__=="__main__":main()
