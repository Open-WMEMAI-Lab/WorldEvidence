"""Render V6 RGB observations from verified integration states."""
import argparse,json,os
from pathlib import Path
import numpy as np
import mujoco
from .continuous import World,STATE,TASKS,DESIGN,METHODS,seeds,path,read,FRAME_STEPS
from .benchmark import sha,save,write
from .resume import valid
SIZE=128
def render(task,d):
    w=World(task,*d["params"][:2]);r=None
    try:
        r=mujoco.Renderer(w.m,height=SIZE,width=SIZE)
        camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:]=[d["table_center"][0],d["table_center"][1],.62]
        camera.distance=2.1 if task=="FetchSlide-v4" else 1.5
        camera.azimuth=135;camera.elevation=-35
        marker=mujoco.mj_name2id(w.m,mujoco.mjtObj.mjOBJ_SITE,"target0")
        if marker>=0:w.m.site_rgba[marker,3]=0
        out=[]
        for t,s in zip(FRAME_STEPS,d["states"]):
            mujoco.mj_setState(w.m,w.d,s,STATE);mujoco.mj_forward(w.m,w.d)
            # Same 2 mm verification contract as successfully executed V5 renderer.
            np.testing.assert_array_equal(np.rint(w.base._get_obs()["observation"][:6]/.002).astype(np.int32),np.rint(d["raw"][t]/.002).astype(np.int32))
            r.update_scene(w.d,camera=camera);im=r.render().copy()
            if im.shape!=(SIZE,SIZE,3) or im.dtype!=np.uint8 or not np.ptp(im):raise RuntimeError("Invalid RGB")
            out.append(im)
        return np.stack(out)
    finally:
        if r is not None:r.close()
        w.close()
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--limit",type=int,default=128);a=ap.parse_args()
    root,out=a.data,a.out;out.mkdir(parents=True,exist_ok=True)
    done=json.loads((root/"complete.json").read_text())
    if done["manifest_sha"]!=sha(root/"manifest.json"):raise RuntimeError("Physical manifest mismatch")
    m=dict(protocol="continuous-v6-rgb",physical_manifest_sha=done["manifest_sha"],size=SIZE,frame_steps=FRAME_STEPS.tolist(),backend=os.environ.get("MUJOCO_GL","default"),mujoco=mujoco.__version__,camera="fixed task-specific distance; 135 azimuth; -35 elevation")
    if (out/"manifest.json").exists() and json.loads((out/"manifest.json").read_text())!=m:raise RuntimeError("Different RGB contract")
    write(out/"manifest.json",m)
    jobs=[]
    for task in TASKS:
        for split in DESIGN:
            for seed in seeds(task,split):
                for method in (("random",) if split in ("train","validation") else METHODS):
                    p=path(out,task,split,seed,method)
                    if not valid(p):jobs.append((task,path(root,task,split,seed,method),p))
    for i,(task,source,p) in enumerate(jobs[:a.limit],1):
        d=read(source);im=render(task,d);p.parent.mkdir(parents=True,exist_ok=True)
        save(p,rgb=im);write(p.with_suffix(".json"),dict(sha256=sha(p),physical_sha=sha(source)))
        if i%16==0:print("RGB",i,"/",min(len(jobs),a.limit),flush=True)
    count=0
    for task in TASKS:
        for split in DESIGN:
            for seed in seeds(task,split):
                for method in (("random",) if split in ("train","validation") else METHODS):
                    count+=valid(path(out,task,split,seed,method))
    print("RGB episodes:",count,"/2560",flush=True)
    if count==2560:write(out/"complete.json",dict(manifest_sha=sha(out/"manifest.json"),episodes=count,frames=count*len(FRAME_STEPS)))
if __name__=="__main__":main()
