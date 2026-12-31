"""Evaluate the retrospective V5 RGB nearest-neighbor outcome predictor."""
import argparse,json,hashlib,zipfile,io
from pathlib import Path
import numpy as np
from .empirical import ci
def read(z,r,m,s):
    x=[];u=[];v=[]
    start,n,_=m["design"][s]
    for i in range(start,start+n):
        p=f"{s}/{i}.npz";b=z.read(p);rb=r.read(p)
        marker=json.loads(r.read(p.replace(".npz",".json")))
        if hashlib.sha256(b).hexdigest()!=marker["physical_sha"] or hashlib.sha256(rb).hexdigest()!=marker["sha256"]:raise RuntimeError("Shard hash")
        with np.load(io.BytesIO(rb),allow_pickle=False) as d:
            im=d["rgb"].astype(np.float32)/255
            im=im.reshape(4,3,6,32,4,32,4,3).mean((4,6));x.append(im.reshape(4,3,6,-1))
        with np.load(io.BytesIO(b),allow_pickle=False) as d:u.append(d["utility"]);v.append(d["success"])
    return np.stack(x),np.stack(u),np.stack(v)
def feat(d,a,mode):
    im=d[0][:,:,max(a-1,0)];init=im[:,:,0];x=[init.reshape(-1,init.shape[-1])/np.sqrt(init.shape[-1])]
    if a and mode!="initial":x.append((im[:,:,-1]-init).reshape(len(x[0]),-1)/np.sqrt(init.shape[-1]))
    if a and mode=="history":x.append((im[:,:,1:]-init[:,:,None]).reshape(len(x[0]),-1)/np.sqrt(5*init.shape[-1]))
    return np.concatenate(x,1)
def run(tr,te,a,mode,n):
    x,y=feat(tr,a,mode),feat(te,a,mode)
    dist=np.maximum((x*x).sum(1)[None]+(y*y).sum(1)[:,None]-2*y@x.T,0)
    cut=np.partition(dist,n-1,axis=1)[:,n-1,None];w=(dist<=cut+1e-7).astype(float);w/=w.sum(1,keepdims=True)
    u=tr[1][:,:,a];choice=(w@u.reshape(len(x),-1)).reshape(len(y),*u.shape[-2:]).argmax(1)
    C,W,_,A,G=te[1].shape;ix=(np.arange(C)[:,None,None],np.arange(W)[None,:,None],a,choice.reshape(C,W,G),np.arange(G)[None,None,:])
    return np.stack([te[1][ix].mean((1,2)),te[2][ix].mean((1,2))],1)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--physical",type=Path,required=True);ap.add_argument("--rgb",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    with zipfile.ZipFile(a.physical) as z,zipfile.ZipFile(a.rgb) as r:
        m=json.loads(z.read("manifest.json"))
        if hashlib.sha256(z.read("manifest.json")).hexdigest()!=json.loads(r.read("manifest.json"))["physical_manifest_sha"]:raise RuntimeError("Manifest mismatch")
        tr=read(z,r,m,"train");va=read(z,r,m,"validation");modes=("initial","post","history")
        settings={(i,mode):max((4,16,32),key=lambda n:run(tr,va,i,mode,n)[:,0].mean()) for i in range(4) for mode in modes};out={}
        for s in ("id","mass","friction","joint","new_joint"):
            te=read(z,r,m,s);v={(i,mode):run(tr,te,i,mode,n) for (i,mode),n in settings.items()}
            out[s]={f'{m["arms"][i]}/{mode}':{metric:ci(vv[:,j]) for j,metric in enumerate(("utility","success"))} for (i,mode),vv in v.items()}
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(dict(status="retrospective_rgb_pixel_knn_control",settings={f"{i}/{mode}":n for (i,mode),n in settings.items()},results=out),indent=2))
if __name__=="__main__":main()
