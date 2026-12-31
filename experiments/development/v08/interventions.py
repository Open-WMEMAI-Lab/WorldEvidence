"""Collect V8 paired physical interventions in continuous worlds. Execute four fixed action sequences after the shared verified 24-step approach, without resetting between approach and intervention."""
import argparse,hashlib,json,os,subprocess,zipfile
from pathlib import Path
import importlib.metadata as md
import numpy as np
import mujoco
from .continuous import World,STATE,TASKS,RANGES,hidden,obs6,q,integration_state
from .calibrate import action
from .confirm import PACKAGES

DESIGN={"train":(2100000,128),"validation":(2200000,32),"id":(2300000,32),
        "mass":(2400000,32),"friction":(2500000,32),"joint":(2600000,32),
        "noisy_joint":(2700000,32)}
P=24; H=32; B=4; SIZE=128
PAST=(8,16,24); FUTURE=(32,40,48,56)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".tmp")
    t.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(t,p)
def save(p,**d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(".tmp")
    with t.open("wb") as f:np.savez_compressed(f,**d)
    os.replace(t,p)
def read(p):
    if sha(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]:raise RuntimeError(f"Bad shard {p}")
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def jobs(root):
    for ti,task in enumerate(TASKS):
        for split,(start,n) in DESIGN.items():
            for seed in range(start+ti*10000,start+ti*10000+n):
                yield task,split,seed,root/task/split/f"{seed}.npz"
def valid(p):
    return p.is_file() and p.with_suffix(".json").is_file() and sha(p)==json.loads(p.with_suffix(".json").read_text())["sha256"]
def commands(seed):
    rng=np.random.default_rng(np.random.SeedSequence([20261126,seed,81]))
    angle=rng.uniform(-np.pi,np.pi);direction=np.array([np.cos(angle),np.sin(angle)])
    out=np.zeros((B,H,4),dtype=np.float64)
    # Exact known commands, not feedback actions inferred from future states.
    # Different continuous direction/speed and pulse duration, fixed total budget.
    for i in range(1,B):
        theta=angle+rng.uniform(-np.pi/3,np.pi/3);speed=rng.uniform(.2,.9);n=int(rng.integers(4,17))
        out[i,:n,:2]=speed*np.array([np.cos(theta),np.sin(theta)])
        out[i,n:n+4,2]=.5
    return direction,out,float(rng.uniform(.04,.14))
def context(task,split,seed):
    mass,friction,sigma=hidden(seed,split)
    direction,cmd,radius=commands(seed)
    nr=np.random.default_rng(np.random.SeedSequence([20261126,seed,82]))
    noise=nr.normal(0,sigma,(P+H+1,6))
    w=World(task,mass,friction);renderer=None
    try:
        renderer=mujoco.Renderer(w.m,height=SIZE,width=SIZE)
        camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        marker=mujoco.mj_name2id(w.m,mujoco.mjtObj.mjOBJ_SITE,"target0")
        if marker>=0:w.m.site_rgba[marker,3]=0
        robot={i for i,b in enumerate(w.m.geom_bodyid) if (mujoco.mj_id2name(w.m,mujoco.mjtObj.mjOBJ_BODY,int(b)) or "").startswith("robot0:")}
        def frame():
            renderer.update_scene(w.d,camera=camera);im=renderer.render().copy()
            if im.shape!=(SIZE,SIZE,3) or im.dtype!=np.uint8 or not np.ptp(im):raise RuntimeError("Invalid render")
            return im
        def run(i,render):
            ob,_=w.env.reset(seed=int(seed));raw=[obs6(ob)];aa=[];tm=[float(w.d.time)];ff=[];rc=[];past=[];future=[];support=[];measured=[raw[0]+noise[0]]
            center=w.d.geom_xpos[w.table,:2].copy();size=w.m.geom_size[w.table,:2].copy()
            camera.lookat[:]=[*center,.62];camera.distance=2.1 if task=="FetchSlide-v4" else 1.5
            camera.azimuth=135;camera.elevation=-35
            goal=np.clip(raw[0][3:5]+radius*direction,center-size+.04,center+size-.04)
            initial=q(measured[0]);approach=np.r_[direction,.10,.50]
            boundary=None
            for t in range(P+H):
                a=action(approach,t,initial,q(measured[-1])) if t<P else cmd[i,t-P]
                ob,_,term,trunc,_=w.env.step(a)
                if term or trunc:raise RuntimeError("Unexpected end")
                raw.append(obs6(ob));measured.append(raw[-1]+noise[t+1]);aa.append(np.array(a,copy=True));tm.append(float(w.d.time));ff.append(w.contact()[1])
                rc.append(sum(1 for c in w.d.contact[:w.d.ncon] if w.obj in {int(c.geom1),int(c.geom2)} and {int(c.geom1),int(c.geom2)}&robot))
                if t+1 in PAST and render:past.append(frame())
                if t+1==P:boundary=integration_state(w)
                if t+1 in FUTURE:
                    support.append(w.support(raw[-1]))
                    if render:future.append(frame())
            d=dict(raw=np.stack(raw),measured=np.stack(measured),actions=np.stack(aa),time=np.array(tm),
                friction=np.array(ff),robot_contact=np.array(rc),support=np.array(support),boundary=boundary,goal=goal,table_center=center,table_size=size)
            if render:d.update(past=np.stack(past),future=np.stack(future))
            return d
        rows=[run(i,True) for i in range(B)];repeat=run(0,False)
        for k,v in repeat.items():np.testing.assert_array_equal(v,rows[0][k])
        for r in rows[1:]:
            for k in ("raw","measured","time"):np.testing.assert_array_equal(r[k][:P+1],rows[0][k][:P+1])
            for k in ("actions","friction","robot_contact"):np.testing.assert_array_equal(r[k][:P],rows[0][k][:P])
            for k in ("past","boundary","goal","table_center","table_size"):np.testing.assert_array_equal(r[k],rows[0][k])
        out={k:np.stack([r[k] for r in rows]) for k in ("raw","measured","actions","time","friction","robot_contact","support","future")}
        out.update(past=rows[0]["past"],boundary=rows[0]["boundary"],goal=rows[0]["goal"],
                   table_center=rows[0]["table_center"],table_size=rows[0]["table_size"],params=np.array([mass,friction,sigma]),commands=cmd)
        np.testing.assert_array_equal(out["actions"][:,P:],cmd)
        audit(out,task,split,seed)
        return out
    finally:
        if renderer is not None:renderer.close()
        w.close()
def audit(d,task,split,seed):
    shapes={"raw":(B,P+H+1,6),"measured":(B,P+H+1,6),"actions":(B,P+H,4),"time":(B,P+H+1),
            "friction":(B,P+H),"robot_contact":(B,P+H),"support":(B,len(FUTURE)),
            "past":(3,SIZE,SIZE,3),"future":(B,len(FUTURE),SIZE,SIZE,3),"commands":(B,H,4)}
    for k,s in shapes.items():
        if d[k].shape!=s:raise RuntimeError(f"Shape {k}: {d[k].shape} != {s}")
    for k in ("raw","measured","actions","time","boundary","params","goal"):
        if not np.isfinite(d[k]).all():raise RuntimeError(f"Nonfinite {k}")
    if d["past"].dtype!=np.uint8 or d["future"].dtype!=np.uint8 or np.abs(d["actions"]).max()>1:raise RuntimeError("Invalid observation/control")
    np.testing.assert_array_equal(d["params"],hidden(seed,split));np.testing.assert_array_equal(d["commands"],commands(seed)[1])
    np.testing.assert_array_equal(d["actions"][:,P:],d["commands"])
    np.testing.assert_allclose(np.diff(d["time"],axis=1),.04,atol=1e-9,rtol=0)
    for k in ("raw","measured","time"):
        np.testing.assert_array_equal(d[k][:,:P+1],np.broadcast_to(d[k][0:1,:P+1],d[k][:,:P+1].shape))
    np.testing.assert_array_equal(d["actions"][:,:P],np.broadcast_to(d["actions"][0:1,:P],d["actions"][:,:P].shape))
    noise=d["measured"]-d["raw"]
    expected=np.random.default_rng(np.random.SeedSequence([20261126,seed,82])).normal(0,d["params"][2],(P+H+1,6))
    np.testing.assert_allclose(noise,np.broadcast_to(expected,noise.shape),atol=1e-12,rtol=0)
    f=d["friction"][np.isfinite(d["friction"])];np.testing.assert_allclose(f,d["params"][1],atol=1e-6)
    pos=d["raw"][:,np.array(FUTURE),3:6]
    ok=np.isfinite(d["friction"][:,np.array(FUTURE)-1])&np.all(abs(pos[...,:2]-d["table_center"])<=d["table_size"],axis=-1)
    np.testing.assert_array_equal(ok,d["support"])
    return pos,ok
def manifest():
    actual={p:md.version(p) for p in PACKAGES}
    if actual!=PACKAGES:raise RuntimeError(f"Wrong original physics versions: {actual}")
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip():raise RuntimeError("Tracked source changed")
    return json.loads(json.dumps(dict(protocol="matched-interventions-v8",code_sha=sha(Path(__file__)),
        git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),packages=actual,design=DESIGN,tasks=TASKS,ranges=RANGES,
        prefix=P,horizon=H,branches=B,past_steps=PAST,future_steps=FUTURE,rgb_size=SIZE,backend=os.environ.get("MUJOCO_GL","default"))))
def snapshot(root,archive):
    items=[p for _,_,_,p in jobs(root) if valid(p)]
    write(root/"checkpoint.json",dict(contexts=len(items),total=sum(1 for _ in jobs(root))))
    if len(items)==sum(1 for _ in jobs(root)):
        write(root/"complete.json",dict(status="actual_matched_interventions_complete",manifest_sha=sha(root/"manifest.json"),
              contexts=len(items),episodes=len(items)*B,transitions=len(items)*B*(P+H),frames=len(items)*(3+B*len(FUTURE))))
    archive.parent.mkdir(parents=True,exist_ok=True);t=archive.with_suffix(".tmp")
    with zipfile.ZipFile(t,"w",compression=zipfile.ZIP_STORED) as z:
        for p in (root/"manifest.json",root/"checkpoint.json",root/"complete.json",*items,*(p.with_suffix(".json") for p in items)):
            if p.is_file():z.write(p,p.relative_to(root))
    os.replace(t,archive);print("Saved",len(items),"contexts",flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);ap.add_argument("--archive",type=Path,required=True);ap.add_argument("--limit",type=int,default=32);a=ap.parse_args()
    if a.limit<1:ap.error("Positive limit required")
    root=a.out;root.mkdir(parents=True,exist_ok=True);m=manifest();p=root/"manifest.json"
    if p.exists() and json.loads(p.read_text())!=m:raise RuntimeError("Different V8 physics contract")
    if not p.exists():write(p,m)
    todo=[j for j in jobs(root) if not valid(j[3])][:a.limit]
    try:
        for i,(task,split,seed,p) in enumerate(todo,1):
            d=context(task,split,seed);save(p,**d);write(p.with_suffix(".json"),dict(sha256=sha(p),seed=seed,exact_idle_replay=True))
            if i%4==0 or i==len(todo):print(task,split,seed,i,"/",len(todo),flush=True)
    finally:snapshot(root,a.archive)
if __name__=="__main__":main()
