"""Aggregate measured results with a context-cluster bootstrap."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=args.out
    manifest=json.loads((out/"manifest.json").read_text())
    complete=json.loads((out/"complete.json").read_text())
    from .collect import sha
    if sha(out/"manifest.json")!=complete["manifest_sha"]:
        raise RuntimeError("Manifest mismatch")
    groups=defaultdict(list)
    paired=defaultdict(dict)
    diagnostics=[]
    for split, spec in manifest["splits"].items():
        for seed in range(spec[0],spec[0]+manifest["contexts"]):
            stem=f"{split}-{seed}"
            r=json.loads((out/"records"/(stem+".json")).read_text())
            if sha(out/"observations"/(stem+".npz"))!=r["public_sha"] or sha(out/"evaluator"/(stem+".npz"))!=r["evaluator_sha"]:
                raise RuntimeError(f"Shard integrity failure: {stem}")
            diagnostics.append(r)
            for e in r["results"]:
                key=(split,e["probe"],e["budget"],e["goal"],e["metric"])
                groups[key].append([e["privileged"],e["bayes"],e["evidence_deficit"],e["classes"]])
                paired[(split,e["budget"],e["goal"],e["metric"],seed)][e["probe"]]=e["bayes"]
    if len(diagnostics)!=complete["contexts"]:
        raise RuntimeError("Incomplete context set")
    rng=np.random.default_rng(20261125)
    def interval(v):
        v=np.asarray(v,dtype=float)
        if len(v)<2: return [float(v.mean()),None,None]
        boot=v[rng.integers(0,len(v),(2000,len(v)))].mean(axis=1)
        return [float(v.mean()),*map(float,np.quantile(boot,[.025,.975]))]
    rows=[]
    for key, vals in sorted(groups.items()):
        v=np.asarray(vals)
        row=dict(zip(("split","probe","budget","goal","metric"),key),n_contexts=len(v))
        for j,name in enumerate(("privileged","bayes","evidence_deficit","classes")):
            row.update(zip((name,name+"_lo",name+"_hi"),interval(v[:,j])))
        rows.append(row)
    contrasts=defaultdict(list)
    for (split,k,g,metric,seed),v in paired.items():
        for probe in ("x_short","y_short"):
            contrasts[(split,k,g,metric,probe)].append(v[probe]-v["idle"])
    paired_rows=[]
    for key,v in sorted(contrasts.items()):
        paired_rows.append(dict(zip(("split","budget","goal","metric","probe"),key),
                                n_contexts=len(v),**dict(zip(("delta","lo","hi"),interval(v)))))
    for name,table in (("oracle_summary.csv",rows),("paired_probe_contrasts.csv",paired_rows)):
        with (out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(table[0]))
            w.writeheader();w.writerows(table)
    # Prespecified diagnostic gate; report every context.
    gate=dict(contexts=len(diagnostics),pilot=manifest["contexts"]<32,
              contexts_with_physical_difference=sum(r["max_terminal_spread_m"]>=.01 for r in diagnostics),
              contexts_with_robot_object_contact=sum(r["robot_object_contact_pairs"]>0 for r in diagnostics),
              contexts_with_nonzero_initial_utility_gap=sum(any(e["budget"]==0 and e["metric"]=="utility" and e["evidence_deficit"]>1e-6 for e in r["results"]) for r in diagnostics),
              contexts_with_cube_movement_ge_3cm=sum(r["max_object_displacement_m"]>=.03 for r in diagnostics),
              note="Diagnostic counts only. Inspect per-context results, contact coverage, policy library and intervals before committing to the full study.")
    (out/"diagnostics.json").write_text(json.dumps(gate,indent=2)+"\n")
    print(json.dumps(gate,indent=2))
if __name__=="__main__":
    main()
