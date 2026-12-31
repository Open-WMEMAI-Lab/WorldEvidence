"""Privileged object-only finite-menu feasibility diagnostic."""
import argparse,json,sys,csv,subprocess
from pathlib import Path
import numpy as np
from native_mpc import CFG,case,env_class,objerr,angle,objsuccess
HERE=Path(__file__).parent;P=json.loads((HERE/"oracle_menu_protocol.json").read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument("--source",required=True,type=Path);p.add_argument("--out",default=HERE/"results"/"oracle",type=Path);a=p.parse_args()
    assert subprocess.check_output(["git","-C",str(a.source),"rev-parse","HEAD"],text=True).strip()==CFG["source_commits"]["ada"]
    assert not subprocess.check_output(["git","-C",str(a.source),"status","--porcelain","--untracked-files=no"],text=True).strip()
    sys.path.insert(0,str(a.source.resolve()));a.out.mkdir(parents=True,exist_ok=True);E=env_class();rows=[]
    for i,seed in enumerate(CFG["test_seeds"]):
        shape=CFG["shapes"][i%len(CFG["shapes"])];c=case(seed,shape);g=c["goal"];direction=c["reference_actions"][0].copy();direction/=np.linalg.norm(direction)
        for branch in CFG["branches"]:
            states=[];actions=[];contacts=[]
            e=E(shape,branch)
            try:
                for amp in P["push_amplitudes"]:
                    for n in P["push_durations_raw"]:
                        act=np.zeros((40,2),np.float32);act[:n]=amp*direction
                        _,s=e.rollout(seed,c["init"],act);states.append(s);actions.append(act);contacts.append(e.receipts[-1]["contacts"])
            finally:e.close()
            # Include original stable reference in menu to certify stable reachability.
            e=E(shape,branch)
            try:
                # reconstruct original vector from the stored reference state, need original c.actions unchanged
                # direction was copied below, original array untouched.
                _,s=e.rollout(seed,c["init"],c["reference_actions"]);states.append(s);actions.append(c["reference_actions"]);contacts.append(e.receipts[-1]["contacts"])
            finally:e.close()
            states=np.stack(states);actions=np.stack(actions);contacts=np.stack(contacts)
            xy=states[:,-1,2:4];errs=np.array([objerr(s[-1],g) for s in states]);best=int(errs.argmin());span=float(np.max(np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)))
            row=dict(seed=seed,shape=shape,branch=branch,menu_size=len(states),best=int(best),best_object_error_px=float(errs[best]),best_angle_rad=angle(states[best,-1,4],g[4]),best_object_success=objsuccess(states[best,-1],g),any_object_success=any(objsuccess(s[-1],g) for s in states),block_endpoint_span_px=span,contact_candidates=int((contacts.sum(1)>0).sum()))
            rows.append(row);np.savez_compressed(a.out/f"{seed}_{branch}.npz",states=states,actions=actions,contacts=contacts,goal=g,errors=errs);print("ORACLE",row,flush=True)
    with (a.out/"metrics.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=="__main__":main()
