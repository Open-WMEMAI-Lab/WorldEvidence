"""Re-render selected real V6 states at 512x512, without executing any new controls."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import mujoco
from .continuous import World,STATE
from .benchmark import save,write,sha
def main():
    ap=argparse.ArgumentParser()
    for k in ("data","figures","out"):ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    m=json.loads((a.data/"manifest.json").read_text());r=json.loads((a.figures/"complete.json").read_text())
    if r["physical_manifest_sha"]!=sha(a.data/"manifest.json"):raise RuntimeError("Wrong source")
    for row in r["selected"]:
        task=row["task"];rel=Path(task)/row["split"]/f'{row["seed"]}-{row["method"]}.npz';p=a.data/rel;dst=out/rel
        if sha(p)!=row["physical_sha"]:raise RuntimeError("Source changed")
        if dst.is_file() and dst.with_suffix(".json").is_file():
            d=json.loads(dst.with_suffix(".json").read_text())
            if d["physical_sha"]==sha(p) and d["sha256"]==sha(dst) and d["resolution"]==512:continue
            raise RuntimeError("Invalid render checkpoint")
        with np.load(p,allow_pickle=False) as z:d={k:z[k] for k in z.files}
        w=World(task,*d["params"][:2]);renderer=None
        try:
            w.m.vis.global_.offwidth=512;w.m.vis.global_.offheight=512
            renderer=mujoco.Renderer(w.m,height=512,width=512)
            camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:]=[*d["table_center"],.62];camera.distance=2.1 if task=="FetchSlide-v4" else 1.5
            camera.azimuth=135;camera.elevation=-35
            marker=mujoco.mj_name2id(w.m,mujoco.mjtObj.mjOBJ_SITE,"target0")
            if marker>=0:w.m.site_rgba[marker,3]=0
            frames=[]
            for t,s in zip(m["frame_steps"],d["states"]):
                mujoco.mj_setState(w.m,w.d,s,STATE);mujoco.mj_forward(w.m,w.d)
                np.testing.assert_array_equal(np.rint(w.base._get_obs()["observation"][:6]/.002).astype(np.int32),np.rint(d["raw"][t]/.002).astype(np.int32))
                renderer.update_scene(w.d,camera=camera);im=renderer.render().copy()
                if im.shape!=(512,512,3) or im.dtype!=np.uint8 or not np.ptp(im):raise RuntimeError("Bad render")
                frames.append(im)
            dst.parent.mkdir(parents=True,exist_ok=True);save(dst,rgb=np.stack(frames));write(dst.with_suffix(".json"),dict(sha256=sha(dst),physical_sha=sha(p),resolution=512))
        finally:
            if renderer is not None:renderer.close()
            w.close()
        print("Verified high-resolution states:",rel,flush=True)
    write(out/"complete.json",dict(status="verified_512px_simulator_rerender",physical_manifest_sha=r["physical_manifest_sha"],episodes=len(r["selected"]),frames=len(r["selected"])*15))
if __name__=="__main__":main()
