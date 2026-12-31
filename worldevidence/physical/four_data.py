"""Read original physical recordings at 3 Hz through LeRobot v3. Use publisher calibration for SO-arm geometry when available; joint space provides its recorded-state target."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from worldevidence import common_physical_planning as old

ROOT=Path("/tmp/worldevidence-four-physical")
OUT=Path("/kaggle/working/output/four-physical")
FPS=3
QUERY=3
HORIZON=18
N=QUERY+HORIZON+1
DOMAINS=("droid","bridge","rt1","soarm")
LEROBOT_PIN="9fda2ddb130ac4a9b5187da776013bdef5c2e609"
URDF_PIN="141aea7bcac2744d92998e30268c413202a56f96"
URDF_BLOB="9552a231d8b23bed68ec15779eba620c5d875ec4"
SOURCES={
    "bridge":("allenai/MolmoAct2-Bridge-Dataset","widowx",5,"observation.images.image_0",
              ("x","y","z","roll","pitch","yaw","pad","gripper")),
    "rt1":("allenai/MolmoAct2-RT-1-Dataset","google_robot",3,"observation.images.image",
           ("x","y","z","rx","ry","rz","rw","gripper")),
    "soarm":("lerobot/svla_so101_pickplace","so100_follower",30,"observation.images.up",
             ("shoulder_pan.pos","shoulder_lift.pos","elbow_flex.pos","wrist_flex.pos","wrist_roll.pos","gripper.pos")),
}
require,sha,read,write=old.REQUIRE,old.SHA,old.READ,old.WRITE


def grid(t, fps):
    """Nearest actual observation, unique indices, no new images or state interpolation."""
    t=np.asarray(t,dtype=np.float64).reshape(-1)
    require(len(t)>=N and np.isfinite(t).all() and (np.diff(t)>0).all(),"Invalid physical timestamps")
    target=t[0]+np.arange(N)/FPS
    require(t[-1]+1e-5>=target[-1],"Recording does not cover seven seconds")
    j=np.searchsorted(t,target)
    right=np.minimum(j,len(t)-1);left=np.maximum(j-1,0)
    ix=np.where(abs(t[left]-target)<=abs(t[right]-target),left,right)
    require(len(set(ix.tolist()))==N,"Repeated physical observation")
    require(np.max(abs(t[ix]-target))<=.5/fps+1e-4,"Physical clock mismatch")
    return ix


def deltas(pose):
    pose=np.asarray(pose,dtype=np.float64)
    require(pose.ndim==2 and pose.shape[1]==7 and np.isfinite(pose).all(),"Invalid seven-channel pose")
    r=Rotation.from_euler("xyz",pose[:,3:6])
    diff=(r[1:]*r[:-1].inv()).as_euler("xyz")
    return np.concatenate([np.diff(pose[:,:3],axis=0),diff,np.diff(pose[:,6:],axis=0)],axis=1).astype(np.float32)


def nominal_so_fk(raw,urdf):
    """Published RoboJEPA SO101 URDF convention, not calibrated physical ground truth.
    The actual source is labelled SO100 and joint units are not certified by its card.
    Keep the native joint measurements for truth; never report this as measured XYZ.
    """
    root=ET.parse(urdf).getroot()
    by_child={j.find("child").get("link"):j for j in root.findall("joint")}
    chain=[];link="gripper_frame_link"
    while link!="base_link":
        j=by_child[link];chain.append(j);link=j.find("parent").get("link")
    chain=chain[::-1]
    joints=SOURCES["soarm"][4][:5]
    names=[x.split(".")[0] for x in joints]
    require([j.get("name") for j in chain if j.get("type")!="fixed"]==names,"URDF chain mismatch")
    raw=np.asarray(raw,dtype=np.float64)
    require(raw.shape[1]==6 and np.isfinite(raw).all(),"Invalid joint recording")
    require(np.max(abs(raw[:,:5]))<=180 and np.min(raw[:,5])>=-1e-4 and np.max(raw[:,5])<=100.0001,
            "Nominal source unit assumption violated")
    poses=[]
    for row in raw:
        mat=np.eye(4)
        for j in chain:
            o=j.find("origin")
            origin=np.eye(4)
            if o is not None:
                origin[:3,3]=np.fromstring(o.get("xyz","0 0 0"),sep=" ")
                origin[:3,:3]=Rotation.from_euler("xyz",np.fromstring(o.get("rpy","0 0 0"),sep=" ")).as_matrix()
            mat=mat@origin
            if j.get("type")!="fixed":
                require(j.get("type")=="revolute","Unexpected URDF joint type")
                axis=np.fromstring(j.find("axis").get("xyz"),sep=" ")
                m=np.eye(4);m[:3,:3]=Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.deg2rad(row[names.index(j.get("name"))])).as_matrix()
                mat=mat@m
        # DROID-conditioned transfer assumes 0=open,1=closed. The SO100
        # source gripper polarity is not independently calibrated here.
        poses.append(np.r_[mat[:3,3],Rotation.from_matrix(mat[:3,:3]).as_euler("xyz"),1-row[5]/100])
    return np.asarray(poses,dtype=np.float32)


def pose_for(domain,raw,urdf=None):
    x=np.asarray(raw,dtype=np.float64)
    require(x.ndim==2 and np.isfinite(x).all(),"Invalid raw recorded state")
    if domain=="droid":
        require(x.shape[1]==7,"DROID schema")
        p=x
    elif domain=="bridge":
        require(x.shape[1]==8 and np.max(abs(x[:,6]))<1e-6,"Bridge padding is not zero")
        require(np.min(x[:,7])>=-1e-4 and np.max(x[:,7])<=1.0001,"Bridge gripper range")
        # RoboJEPA publisher bridge.md: original state gripper is open fraction.
        p=np.c_[x[:,:6],1-x[:,7]]
    elif domain=="rt1":
        require(x.shape[1]==8 and np.max(abs(np.linalg.norm(x[:,3:7],axis=1)-1))<.02,"RT-1 quaternion convention/length")
        require(np.min(x[:,7])>=-1e-4 and np.max(x[:,7])<=1.0001,"RT-1 gripper range")
        # Ai2 metadata explicitly rx,ry,rz,rw; RoboJEPA google_robot.md.
        p=np.c_[x[:,:3],Rotation.from_quat(x[:,3:7]).as_euler("xyz"),x[:,7]]
    else:
        require(domain=="soarm" and urdf is not None,"Missing nominal URDF")
        p=nominal_so_fk(x,urdf)
    return p.astype(np.float32)


def freeze(domain,records,identity):
    ids=list(records)
    split=old.protocol.split(ids)
    lock=dict(domain=domain,identity=identity,fps=FPS,query=QUERY,horizon=HORIZON,records=records,split=split)
    path=OUT/domain/"corpus.json"
    if path.exists():
        require(read(path)==lock,"Registered corpus changed")
    else:write(path,lock)


def store(domain,eid,frames,raw,pose,clock,indices,records):
    frames=np.asarray(frames);raw=np.asarray(raw,dtype=np.float32);clock=np.asarray(clock,dtype=np.float64)
    require(frames.ndim==4 and frames.shape[:2]==(N,3) and frames.dtype==np.uint8,"Invalid recorded RGB")
    require(raw.shape[0]==N and pose.shape==(N,7) and clock.shape==(N,),"Invalid recorded channels")
    a=deltas(pose)
    arrays=dict(frames=frames,raw_state=raw,states=pose,actions=a,timestamp=clock)
    path=ROOT/domain/"clips"/(hashlib.sha256(eid.encode()).hexdigest()[:24]+".npz")
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix(".partial.npz");np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
    with np.load(path,allow_pickle=False) as f:
        require(set(f.files)==set(arrays) and all(np.array_equal(f[k],v) for k,v in arrays.items()),"Export changed")
    records[eid]=dict(file=path.name,sha256=sha(path),arrays={k:old.array_hash(v) for k,v in arrays.items()},
                      indices=[int(i) for i in indices],clock_error_s=float(np.max(abs(clock-clock[0]-np.arange(N)/FPS))))


def clip(domain,corpus,eid):
    r=corpus["records"][eid];p=ROOT/domain/"clips"/r["file"]
    require(sha(p)==r["sha256"],"Physical export changed")
    with np.load(p,allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
    require({k:old.array_hash(v) for k,v in arrays.items()}==r["arrays"],"Physical array identity changed")
    return arrays


def droid():
    if not (old.OUT/"corpus.json").exists():old.export_droid()
    c=read(old.OUT/"corpus.json");records={}
    for eid in c["records"]:
        data=old.read_clip(c,eid)
        native_indices=np.asarray(c["records"][eid]["indices"],dtype=np.int64)
        require(len(native_indices)==len(data["frames"]),"Publisher camera-index count mismatch")
        t=(native_indices-native_indices[0])/15.0
        require(np.allclose(np.diff(t),1/c["fps"]),"Publisher frame spacing mismatch")
        ix=grid(t,c["fps"])
        p=pose_for("droid",data["states"][ix])
        store("droid",eid,data["frames"][ix],data["states"][ix],p,t[ix],ix,records)
    freeze("droid",records,dict(dataset=c["dataset"],publisher_release=c["publisher_release"],
                               original_corpus_sha256=sha(old.OUT/"corpus.json"),pose="recorded Cartesian",source_fps=5,
                               time_basis="publisher frame indices / nominal 15 Hz camera clock; not measured timestamp"))


def urdf():
    # Use the pinned publisher geometry.
    path=ROOT/"so101_new_calib.urdf"
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["curl","--fail","--location","--retry","3","--output",str(path),
          f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{URDF_PIN}/Simulation/SO101/so101_new_calib.urdf"],check=True)
    data=path.read_bytes()
    require(hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==URDF_BLOB,"URDF publisher blob mismatch")
    return path


def lerobot(domain):
    from huggingface_hub import HfApi,hf_hub_download
    import pyarrow.parquet as pq
    repo,robot,fps,camera,names=SOURCES[domain]
    folder=ROOT/domain/"publisher"
    dest=OUT/domain/"source-lock.json"
    prev=read(dest) if dest.exists() else None
    info=HfApi().dataset_info(repo,revision=prev["revision"] if prev else None,files_metadata=True)
    available={f.rfilename:f for f in info.siblings}
    files={}
    def verify(key,path):
        f=available[key];p=Path(path)
        require(p.stat().st_size==f.size,"Truncated publisher file")
        digest=sha(p)
        if f.lfs:require(digest==f.lfs.sha256,"LFS digest mismatch")
        else:
            h=hashlib.sha1(f"blob {f.size}\0".encode())
            with p.open("rb") as stream:
                for block in iter(lambda:stream.read(2**20),b""):h.update(block)
            require(h.hexdigest()==f.blob_id,"Publisher blob mismatch")
        files[key]=digest
        return p
    def get(key):
        return verify(key,hf_hub_download(repo,key,repo_type="dataset",revision=info.sha,local_dir=folder))
    meta=read(get("meta/info.json"))
    require(meta["codebase_version"]=="v3.0" and meta["robot_type"]==robot and meta["fps"]==fps,"Unexpected physical release schema")
    feat=meta["features"]["observation.state"]["names"]
    require(tuple(feat["motors"] if isinstance(feat,dict) else feat)==names,"Native joint/pose order changed")
    require(meta["features"][camera]["dtype"]=="video","Missing registered camera")
    rows={}
    for key in sorted(k for k in available if k.startswith("meta/episodes/") and k.endswith(".parquet")):
        for row in pq.read_table(get(key)).to_pylist():
            e=int(row["episode_index"])
            require(e not in rows,"Duplicate episode catalog entry");rows[e]=row
    require(len(rows)==meta["total_episodes"],"Incomplete episode catalog")
    # One pre-registered storage shard with at least 16 complete duration-qualified
    # episodes. Restricts download volume; no selection using model outcomes.
    groups={}
    for e,r in rows.items():
        if r["length"]>=7*fps+1:
            key=(r["data/chunk_index"],r["data/file_index"])
            groups.setdefault(key,[]).append(e)
    eligible=[k for k,v in groups.items() if len(v)>=16]
    require(eligible,"No shard with 16 seven-second episodes; no substitution")
    group=min(eligible,key=lambda k:hashlib.sha256(f"WE-four-v1:{repo}:{k}".encode()).hexdigest())
    selected=sorted(groups[group],key=lambda e:hashlib.sha256(f"WE-four-v1:{repo}:{e}".encode()).hexdigest())[:16]
    for key in sorted(k for k in available if k.startswith("meta/")):
        get(key)
    for e in selected:
        r=rows[e]
        get(meta["data_path"].format(chunk_index=r["data/chunk_index"],file_index=r["data/file_index"]))
        for cam,f in meta["features"].items():
            if f["dtype"]!="video":continue
            get(meta["video_path"].format(video_key=cam,chunk_index=r[f"videos/{cam}/chunk_index"],file_index=r[f"videos/{cam}/file_index"]))
    lock=dict(dataset=repo,revision=info.sha,robot=robot,source_fps=fps,camera=camera,selected=selected,
              source_files=files,reader=LEROBOT_PIN,pose="nominal SO101 geometry; unverified calibration/polarity" if domain=="soarm" else "publisher documented Cartesian state convention",
              urdf_sha256=sha(urdf()) if domain=="soarm" else None)
    require(prev is None or prev==lock,"Source lock changed")
    write(dest,lock)
    source=old.pin_source(ROOT/"lerobot-source","https://github.com/huggingface/lerobot.git",LEROBOT_PIN)
    sys.path.insert(0,str(source/"src"))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds=LeRobotDataset(repo,root=folder,revision=info.sha,episodes=selected,return_uint8=True)
    require(Path(sys.modules["lerobot"].__file__).resolve().is_relative_to(source.resolve()),"Wrong native dataset reader")
    tab=ds.select_columns(["episode_index","frame_index","timestamp","observation.state"])
    ids=np.asarray(tab["episode_index"]).reshape(-1)
    frame=np.asarray(tab["frame_index"]).reshape(-1)
    time=np.asarray(tab["timestamp"],dtype=np.float64).reshape(-1)
    records={}
    for e in selected:
        ix=np.flatnonzero(ids==e)
        require(len(ix)==rows[e]["length"] and np.array_equal(frame[ix],np.arange(len(ix))),"Episode frame alignment")
        j=grid(time[ix],fps);chosen=ix[j];observations=[];raw=[]
        for k in chosen:
            item=ds[int(k)]
            require(int(item["episode_index"])==e and int(item["frame_index"])==int(frame[k]),"Native video row mismatch")
            img=item[camera].detach().cpu().numpy()
            require(img.dtype==np.uint8 and img.ndim==3 and img.shape[0]==3,"Native RGB decoder did not deliver uint8 CHW")
            observations.append(img);raw.append(item["observation.state"].detach().cpu().numpy())
        raw=np.stack(raw);pose=pose_for(domain,raw,urdf() if domain=="soarm" else None)
        frames=np.stack(observations)
        require(np.any(frames!=0),"Empty camera stream; no substitution")
        store(domain,f"{repo}:{e}",frames,raw,pose,time[chosen],frame[chosen],records)
    freeze(domain,records,lock)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--domain",choices=DOMAINS,required=True)
    p.add_argument("--allow-so-nominal-proxy",action="store_true")
    a=p.parse_args()
    os.environ.setdefault("HF_HOME",str(ROOT/"hf-cache"))
    require(a.domain!="soarm" or a.allow_so_nominal_proxy,
            "SO-arm metadata does not establish calibrated Cartesian pose; explicit proxy mode is required")
    if a.domain=="droid":droid()
    else:lerobot(a.domain)


if __name__=="__main__":main()
