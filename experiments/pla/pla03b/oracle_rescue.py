import argparse,json,sys,csv,subprocess
from pathlib import Path
import numpy as np
from native_mpc import CFG,case,env_class,objerr,angle,objsuccess
HERE=Path(__file__).parent;P=json.loads((HERE/"oracle_rescue_protocol.json").read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,default=HERE/"results"/"oracle_rescue");a=p.parse_args()
 assert subprocess.check_output(["git","-C",str(a.source),"rev-parse","HEAD"],text=True).strip()==CFG["source_commits"]["ada"];sys.path.insert(0,str(a.source.resolve()));E=env_class();a.out.mkdir(parents=True,exist_ok=True);rows=[]
 for i,seed in enumerate(CFG["test_seeds"]):
    shape=CFG["shapes"][i%2];c=case(seed,shape);g=c["goal"];direction=np.arctan2(c["reference_actions"][0,1],c["reference_actions"][0,0]);e=E(shape,"reversal")
    ss=[];aa=[];ct=[]
    try:
        for mag in P["amplitudes"]:
            for n in P["durations"]:
                for deg in P["angle_offsets_deg"]:
                    rad=direction+np.deg2rad(deg);act=np.zeros((40,2),np.float32);act[:n]=mag*np.array([np.cos(rad),np.sin(rad)])
                    _,s=e.rollout(seed,c["init"],act);ss.append(s);aa.append(act);ct.append(e.receipts[-1]["contacts"])
    finally:e.close()
    ss=np.stack(ss);aa=np.stack(aa);ct=np.stack(ct);pos=np.array([objerr(s[-1],g) for s in ss]);ang=np.array([angle(s[-1,4],g[4]) for s in ss]);cost=(pos/20)**2+(ang/(np.pi/9))**2
    ok=(pos<20)&(ang<np.pi/9);best=int(np.argmin(cost));r=dict(seed=seed,shape=shape,n=len(ss),n_success=int(ok.sum()),best_joint_position_px=float(pos[best]),best_joint_angle_rad=float(ang[best]),best_min_position_px=float(pos.min()))
    rows.append(r);np.savez_compressed(a.out/f"{seed}.npz",states=ss,actions=aa,contacts=ct,goal=g,pos=pos,angle=ang,success=ok)
    print("RESCUE",r,flush=True)
 with (a.out/"metrics.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=="__main__":main()
