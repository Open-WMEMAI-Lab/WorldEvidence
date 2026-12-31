"""Generate the prespecified paired physical-feasibility cohort independently of model inference."""
import argparse,json,sys,csv,subprocess
from pathlib import Path
import numpy as np
from native_mpc import CFG,env_class,objerr,angle,native_success
HERE=Path(__file__).parent;P=json.loads((HERE/"paired_goal_protocol.json").read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,default=HERE/"results"/"paired_goals");a=p.parse_args()
 assert subprocess.check_output(["git","-C",str(a.source),"rev-parse","HEAD"],text=True).strip()==CFG["source_commits"]["ada"]
 sys.path.insert(0,str(a.source.resolve()));a.out.mkdir(parents=True,exist_ok=True);E=env_class();rows=[]
 for k,seed in enumerate(P["seeds"]):
    rng=np.random.default_rng(seed);shape=P["shapes"][k%2];cx,cy=rng.uniform(195,245),rng.uniform(210,295);init=np.array([cx-65,cy+rng.uniform(-10,10),cx,cy,rng.uniform(-.25,.25),0,0])
    menu=[]
    for mag in P["amplitudes"]:
        for dur in P["durations"]:
            for deg in P["direction_offsets_deg"]:
                cmd=np.zeros((40,2),np.float32);theta=np.deg2rad(deg);cmd[:dur]=mag*np.array([np.cos(theta),np.sin(theta)])
                menu.append(cmd)
    arrays={};visuals={}
    for branch in CFG["branches"]:
        e=E(shape,branch);states=[];obs=[];ct=[]
        try:
            for m in menu:
                o,s=e.rollout(seed,init,m);states.append(s);obs.append(o["visual"][-1:]);ct.append(e.receipts[-1]["contacts"])
        finally:e.close()
        arrays[branch]=np.stack(states);visuals[branch]=np.concatenate(obs,axis=0);arrays[branch+"_contacts"]=np.stack(ct)
    s=arrays["stable"][:,-1];r=arrays["reversal"][:,-1];start=arrays["stable"][0,0];lim=P["matching_limits"]
    joint=np.linalg.norm(s[:,None,:4]-r[None,:,:4],axis=-1);xy=np.linalg.norm(s[:,None,2:4]-r[None,:,2:4],axis=-1);ang=np.abs((s[:,None,4]-r[None,:,4]+np.pi)%(2*np.pi)-np.pi)
    dis_s=np.linalg.norm(s[:,2:4]-start[2:4],axis=-1);dis_r=np.linalg.norm(r[:,2:4]-start[2:4],axis=-1)
    score=np.minimum(dis_s[:,None],dis_r[None,:]);ok=(xy<lim["object_xy_px"])&(ang<lim["object_angle_rad"])&(joint<lim["agent_and_object_joint_px"])&(score>=P["minimum_goal_translation_px"])
    meta=dict(seed=seed,shape=shape,num_candidates=len(menu),matching_pairs=int(ok.sum()),accepted=bool(ok.any()))
    result={**arrays,"actions":np.stack(menu),"init":start,"valid_pair_mask":ok}
    if ok.any():
        i,j=np.unravel_index(np.argmax(np.where(ok,score,-np.inf)),score.shape);assert native_success(r[j],s[i])
        meta.update(stable_candidate=int(i),reversal_candidate=int(j),goal_translation_px=float(dis_s[i]),reversal_translation_px=float(dis_r[j]),paired_obj_diff_px=float(xy[i,j]),paired_angle_diff_rad=float(ang[i,j]),paired_joint_diff_px=float(joint[i,j]))
        # actual target observation and proven stable/reversal reference paths
        result.update(goal_state=s[i],goal_visual=visuals["stable"][i],goal_proprio=s[i][[0,1,5,6]],reference_stable=arrays["stable"][i],reference_reversal=arrays["reversal"][j],reference_stable_actions=menu[i],reference_reversal_actions=menu[j])
    np.savez_compressed(a.out/f"{seed}.npz",**result);rows.append(meta);print("PAIRED_GOAL",meta,flush=True)
 (a.out/"receipt.json").write_text(json.dumps(rows,indent=2)+"\n")
if __name__=="__main__":main()
