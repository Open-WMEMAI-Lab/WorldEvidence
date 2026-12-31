"""Load Berkeley AUTOLAB UR5 recordings through the IPEC conversion of Open X-Embodiment. Use original per-episode TCP positions, quaternions and gripper closedness for recorded-data evaluation."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from worldevidence import physical_four_data as data

REPO = "IPEC-COMMUNITY/berkeley_autolab_ur5_lerobot"
CAMERA = "observation.images.image"
NAMES = ("x","y","z","rx","ry","rz","rw","gripper")
FPS = 5
ROOT = data.ROOT / "ur5" / "publisher"
OUT = data.OUT / "ur5"
require,read,write,sha = data.require,data.read,data.write,data.sha


def pose(raw):
    x=np.asarray(raw,dtype=np.float64)
    require(x.ndim==2 and x.shape[1]==8 and np.isfinite(x).all(),"Invalid measured UR5 state")
    require(np.max(abs(np.linalg.norm(x[:,3:7],axis=1)-1))<.02,"UR5 quaternion norm")
    require(np.all(np.minimum(abs(x[:,7]),abs(x[:,7]-1))<1e-5),"UR5 closedness must be binary")
    return np.c_[x[:,:3],Rotation.from_quat(x[:,3:7]).as_euler("xyz"),x[:,7]].astype(np.float32)


def decode(path,indices,length):
    # Verify original decoded frame count and stream clock before selecting.
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_frames",
        "-show_entries","frame=best_effort_timestamp_time,width,height","-of","json",str(path)],text=True))["frames"]
    require(len(probe)==length,"UR5 video/data length mismatch")
    pts=np.asarray([float(r["best_effort_timestamp_time"]) for r in probe])
    require(np.allclose(pts-pts[0],np.arange(length)/FPS,rtol=0,atol=.002),"UR5 video clock mismatch")
    require(all((r["width"],r["height"])==(640,480) for r in probe),"UR5 resolution mismatch")
    expr="+".join(f"eq(n\\,{int(i)})" for i in indices)
    raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-map","0:v:0","-vf","select="+expr,
             "-vsync","0","-f","rawvideo","-pix_fmt","rgb24","-"])
    require(len(raw)==len(indices)*480*640*3,"Missing selected camera frames")
    return np.frombuffer(raw,dtype=np.uint8).reshape(len(indices),480,640,3).transpose(0,3,1,2).copy()


def export():
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    ROOT.mkdir(parents=True,exist_ok=True)
    lockpath=OUT/"source-lock.json"
    previous=read(lockpath) if lockpath.exists() else None
    info=HfApi().dataset_info(REPO,revision=previous["revision"] if previous else None,files_metadata=True)
    files={x.rfilename:x for x in info.siblings}
    hashes={}
    def get(key):
        f=files[key]
        require(f.size is not None,"Missing publisher file size")
        if not (ROOT/key).exists():
            require(shutil.disk_usage(ROOT).free>f.size+2**30,"Insufficient scratch")
        p=Path(hf_hub_download(REPO,key,repo_type="dataset",revision=info.sha,local_dir=ROOT))
        require(p.stat().st_size==f.size,"Incomplete publisher file")
        digest=sha(p)
        if f.lfs:
            require(digest==f.lfs.sha256,"Publisher file digest mismatch")
        else:
            h=hashlib.sha1(f"blob {f.size}\0".encode())
            with p.open("rb") as stream:
                for block in iter(lambda:stream.read(2**20),b""):h.update(block)
            require(h.hexdigest()==f.blob_id,"Publisher Git blob mismatch")
        hashes[key]=digest
        return p
    meta=read(get("meta/info.json"))
    require(meta["codebase_version"]=="v2.0" and meta["robot_type"]=="ur5" and meta["fps"]==FPS,
            "Unexpected publisher schema")
    require(tuple(meta["features"]["observation.state"]["names"]["motors"])==NAMES,
            "Unexpected Cartesian state convention")
    require(meta["features"][CAMERA]["shape"]==[480,640,3],"Unexpected camera")
    episodes=[json.loads(s) for s in get("meta/episodes.jsonl").read_text().splitlines() if s.strip()]
    catalog={int(r["episode_index"]):r for r in episodes}
    require(len(catalog)==len(episodes)==meta["total_episodes"],"Incomplete episode catalog")
    eligible=[e for e,r in catalog.items() if r["length"]>=7*FPS+1]
    selected=sorted(eligible,key=lambda e:hashlib.sha256(f"WE-ur5-v1:{e}".encode()).hexdigest())[:16]
    require(len(selected)==16,"Insufficient duration-qualified episodes")
    # Freeze identities before any model evaluation. No replacement based on scores.
    records={}
    for e in selected:
        kw=dict(episode_chunk=e//meta["chunks_size"],episode_index=e,video_key=CAMERA)
        p=get(meta["data_path"].format(**kw))
        v=get(meta["video_path"].format(**kw))
        t=pq.read_table(p,columns=["episode_index","frame_index","timestamp","observation.state"]).to_pydict()
        ids=np.asarray(t["episode_index"]).reshape(-1)
        frame=np.asarray(t["frame_index"]).reshape(-1)
        clock=np.asarray(t["timestamp"],dtype=np.float64).reshape(-1)
        length=catalog[e]["length"]
        require(len(ids)==length and np.all(ids==e) and np.array_equal(frame,np.arange(length)),"Wrong native episode")
        require(np.allclose(clock-clock[0],np.arange(length)/FPS,rtol=0,atol=.002),"UR5 row clock mismatch")
        ix=data.grid(clock,FPS)
        raw=np.asarray(t["observation.state"],dtype=np.float32)[ix]
        rgb=decode(v,ix,length)
        data.store("ur5",f"{REPO}:{e}",rgb,raw,pose(raw),clock[ix],frame[ix],records)
    lock=dict(dataset=REPO,revision=info.sha,robot="ur5",source_fps=FPS,camera=CAMERA,
              selected=selected,eligible_episodes=len(eligible),source_files=hashes,
              pose="recorded Cartesian base-frame xyz, xyzw, binary gripper closedness",
              original="https://sites.google.com/view/berkeley-ur5/home",
              lineage="IPEC conversion of Berkeley AUTOLAB UR5 / OXE; not an independent copy of OXE")
    require(previous is None or previous==lock,"UR5 source lock changed")
    write(lockpath,lock)
    data.freeze("ur5",records,lock)


if __name__=="__main__":
    export()
