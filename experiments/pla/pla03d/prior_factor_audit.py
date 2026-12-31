"""Replay all saved PLA03B/C reversal commands under compound, damping-only, mass-only and stable dynamics for exploratory analysis."""
from pathlib import Path
import argparse,json,sys
import numpy as np
def main():
    p=argparse.ArgumentParser();p.add_argument('--prior-b',type=Path,required=True);p.add_argument('--prior-c',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path[:0]=[str(a.prior_c.resolve()),str(a.source.resolve())]
    import native_mpc as nm
    n=nm.CFG['mechanisms'];original={k:v.copy() for k,v in n.items()}
    rows=[]
    for tag,root in [('PLA03B',a.prior_b/'results'/'test'),('PLA03C',a.prior_c/'results')]:
      files=sorted(root.rglob('reversal/*/evidence.npz'))
      for f in files:
        rec=json.loads((f.parent/'result.json').read_text());arm=rec['arm']
        if arm not in ['frozen','adajepa','optta','visual_only','proprio_only']:continue
        with np.load(f) as z:
          init=z['init'];u=z['actions'];expected=z['states'];goal=z['goal']
        seed,shape=rec['seed'],rec['shape'];sim={}
        for variant,ms,dp in [('compound',3.,.12),('damping_only',1.,.12),('mass_only',3.,.65),('stable',1.,.65)]:
          n['B']={'mass_scale':ms,'damping':dp}
          e=nm.env_class()(shape,'reversal')
          try:
            o,s=e.rollout(seed,init,u);sim[variant]=s
          finally:e.close()
        n.update({k:v.copy() for k,v in original.items()})
        # Original archive must be reproducible before using the decomposition.
        np.testing.assert_allclose(sim['compound'],expected,rtol=0,atol=1e-5)
        row=dict(stage=tag,path=str(f.relative_to(root)),seed=seed,shape=shape,arm=arm,steps=len(u),
          compound_replay_max_abs=float(np.max(np.abs(sim['compound']-expected))),
          mass_only_vs_stable_max_abs=float(np.max(np.abs(sim['mass_only']-sim['stable']))),
          compound_vs_damping_only_max_abs=float(np.max(np.abs(sim['compound']-sim['damping_only']))),
          damping_vs_stable_endpoint_px=float(np.linalg.norm(sim['damping_only'][-1,2:4]-sim['stable'][-1,2:4])))
        rows.append(row);print('PRIOR_REPLAY',tag,seed,arm,row['mass_only_vs_stable_max_abs'],row['compound_vs_damping_only_max_abs'],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
