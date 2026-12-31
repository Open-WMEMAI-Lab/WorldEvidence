"""Render RGB observations from saved MuJoCo integration states."""
import argparse,json,os
from pathlib import Path
import numpy as np
import mujoco
from .physics import FetchWorld
from .protocol import quantize
from .live import STATE
from .benchmark import sha,save,write
from .resume import valid

SIZE=128
def render_context(d,m):
    frames=[]
    for wi,(mass,friction) in enumerate(d["params"]):
        w=FetchWorld(float(mass),float(friction));renderer=None
        try:
            renderer=mujoco.Renderer(w.model,height=SIZE,width=SIZE)
            camera=mujoco.MjvCamera()
            camera.type=mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:]=d["table_center"]+[0,0,d["table_size"][2]+.12]
            camera.distance=1.5;camera.azimuth=135.;camera.elevation=-35.
            target=mujoco.mj_name2id(w.model,mujoco.mjtObj.mjOBJ_SITE,"target0")
            if target>=0:w.model.site_rgba[target,3]=0
            arms=[]
            for arm in range(1,len(m["arms"])):
                images=[]
                for j,t in enumerate(m["frame_steps"]):
                    mujoco.mj_setState(w.model,w.data,d["states"][wi,arm,0,j],STATE)
                    mujoco.mj_forward(w.model,w.data)
                    np.testing.assert_array_equal(quantize(w.base._get_obs()),d["q"][wi,arm,0,t])
                    renderer.update_scene(w.data,camera=camera)
                    image=renderer.render().copy()
                    if image.shape!=(SIZE,SIZE,3) or image.dtype!=np.uint8 or np.ptp(image)==0:
                        raise RuntimeError("Invalid physical RGB render")
                    images.append(image)
                arms.append(np.stack(images))
            frames.append(np.stack(arms))
        finally:
            if renderer is not None:renderer.close()
            w.close()
    rgb=np.stack(frames)
    if not np.all(rgb[:,:,0]==rgb[0,0,0]):raise RuntimeError("Initial RGB differs across hidden worlds or probe schedules")
    return rgb
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--limit",type=int,default=112);a=ap.parse_args()
    if a.limit<0:ap.error("Negative limit")
    root,out=a.data,a.out;out.mkdir(parents=True,exist_ok=True)
    m=json.loads((root/"manifest.json").read_text());done=json.loads((root/"complete.json").read_text())
    digest=sha(root/"manifest.json")
    if m["protocol"]!="live-push-v5" or done["manifest_sha"]!=digest:raise RuntimeError("Wrong physical dataset")
    contract=dict(protocol="live-push-v5-rgb",physical_manifest_sha=digest,size=SIZE,frame_steps=m["frame_steps"],
                  camera=dict(distance=1.5,azimuth=135,elevation=-35,lookat="table_center + [0,0,table_half_height+.12]"),
                  renderer=os.environ.get("MUJOCO_GL","default"),mujoco=mujoco.__version__,target_marker_hidden=True)
    mp=out/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=contract:raise RuntimeError("RGB renderer contract changed")
    write(mp,contract)
    todo=[]
    for split,(start,n,_) in m["design"].items():
        (out/split).mkdir(exist_ok=True)
        for seed in range(start,start+n):
            p=out/split/f"{seed}.npz"
            if not valid(p):todo.append((split,seed,p))
    for split,seed,p in todo[:a.limit]:
        source=root/split/f"{seed}.npz"
        if not valid(source):raise RuntimeError("Invalid physical shard")
        with np.load(source,allow_pickle=False) as d:rgb=render_context(d,m)
        save(p,rgb=rgb);write(p.with_suffix(".json"),dict(seed=seed,physical_sha=sha(source),sha256=sha(p)))
        print(split,seed,rgb.shape,flush=True)
    count=sum(valid(out/s/f"{i}.npz") for s,(start,n,_) in m["design"].items() for i in range(start,start+n))
    if count==done["contexts"]:write(out/"complete.json",dict(manifest_sha=sha(mp),contexts=count,frames=count*4*3*len(m["frame_steps"])))
    print(f"RGB contexts: {count}/{done['contexts']}",flush=True)
if __name__=="__main__":main()
