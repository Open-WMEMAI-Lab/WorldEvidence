"""Explore the frozen V3 empirical outcome distribution under two planning rules using source training data and held-out records."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

DATA_SHA = "de2ca3e483a15873e6da945beaa535bcfeaa3e2106fdb9ee78f4d4943dab74cb"
SPLITS = ("id", "mass", "friction", "joint")
GRID = (4, 16, 64, 256)

def sha(p):
    return hashlib.file_digest(p.open("rb"), "sha256").hexdigest()

def read(root, m, split):
    start, count, _ = m["design"][split]
    result = []
    for seed in range(start, start + count):
        p = root / split / f"{seed}.npz"
        if sha(p) != json.loads(p.with_suffix(".json").read_text())["sha256"]:
            raise ValueError(f"Invalid shard: {p}")
        with np.load(p, allow_pickle=False) as d:
            q = d["q"][:, m["probes"]].astype(np.float64) * .002
            a = d["a"][:, m["probes"]].astype(np.float64)
            x = q[:, 0, 0]
            y = d["raw"][:, :, -1, 3:6] - x[:, None, 3:6]
            result.append((q, a, x, y, d["supported"], d["utility"], d["success"]))
    return tuple(np.stack(v) for v in zip(*result))

def features(d, p, k, history):
    q, a, x = d[:3]
    # Fixed physical units; no normalization estimated on test data.
    parts = [x.reshape(-1, 6) / (.15 * np.sqrt(6))]
    if history and k:
        delta = q[:, :, p, 1:k+1] - q[:, :, p, :1]
        parts += [delta.reshape(len(parts[0]), -1) / (.10 * np.sqrt(6*k)),
                  a[:, :, p, :k].reshape(len(parts[0]), -1) / np.sqrt(4*k)]
    return np.concatenate(parts, axis=1)

def neighbors(train, query, p, k, history):
    x, y = features(train,p,k,history), features(query,p,k,history)
    dist = np.maximum((y*y).sum(1)[:,None] + (x*x).sum(1)[None] - 2*y@x.T, 0)
    # Stable deterministic tie order; include ALL exact cutoff ties in weights.
    return dist

def distribution(train, query, p, k, history, n):
    dist = neighbors(train,query,p,k,history)
    cut = np.partition(dist,n-1,axis=1)[:,n-1,None]
    w = (dist <= cut + 1e-12).astype(float)
    w /= w.sum(1,keepdims=True)
    y, s, u, _ = train[3:]
    A,G = u.shape[-2:]
    yy = (w @ y.reshape(-1,A*3)).reshape(-1,A,3)
    ss = w @ s.reshape(-1,A)
    uu = (w @ u.reshape(-1,A*G)).reshape(-1,A,G)
    return yy,ss,uu

def choose(dist, offsets, rule):
    y,s,u = dist
    if rule == "expectation":
        return u.argmax(1)
    return (s[:,:,None] * np.maximum(0,1-np.linalg.norm(
        y[:,:,None,:2]-offsets,axis=-1)/.20)).argmax(1)

def evaluate(d, choice):
    u,success = d[-2:]
    C,W,A,G = u.shape
    choice = choice.reshape(C,W,G)
    ids = (np.arange(C)[:,None,None],np.arange(W)[None,:,None],
           choice,np.arange(G)[None,None,:])
    return u[ids].mean((1,2)),success[ids].mean((1,2))

def fit(train,val,m,history):
    offsets=np.array(m["offsets"])
    vals={}
    for n in GRID:
        scores=[]
        for p in range(len(m["probes"])):
            for k in m["budgets"]:
                dist=distribution(train,val,p,k,history,n)
                scores.append(evaluate(val,choose(dist,offsets,"expectation"))[0].mean())
        vals[n]=float(np.mean(scores))
    return max(GRID,key=lambda n:vals[n]),vals

def ci(x):
    x=np.asarray(x)
    rng=np.random.default_rng(20261125)
    b=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    root=args.data; out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if sha(root/"manifest.json")!=DATA_SHA: raise ValueError("Wrong physical dataset")
    m=json.loads((root/"manifest.json").read_text())
    if json.loads((root/"complete.json").read_text())["manifest_sha"]!=DATA_SHA: raise ValueError("Incomplete dataset")
    train,val=read(root,m,"train"),read(root,m,"validation")
    settings={mode:fit(train,val,m,mode=="history") for mode in ("blind","history")}
    (out/"settings.json").write_text(json.dumps(settings,indent=2))
    offsets=np.array(m["offsets"]); records=[]; summary={}
    for split in SPLITS:
        d=read(root,m,split)
        primary={}
        for mode,(n,_) in settings.items():
            for p,probe in enumerate(m["probes"]):
                for k in m["budgets"]:
                    dist=distribution(train,d,p,k,mode=="history",n)
                    for rule in ("expectation","mean_endpoint"):
                        u,s=evaluate(d,choose(dist,offsets,rule))
                        records.extend(dict(split=split,mode=mode,probe=probe,budget=k,
                                            rule=rule,context=c,utility=float(x),success=float(y))
                                       for c,(x,y) in enumerate(zip(u,s)))
                        if probe!=0 and k==40:
                            primary.setdefault((mode,rule),[]).append(np.stack([u,s],axis=-1))
        summary[split]={}
        for (mode,rule),v in primary.items():
            x=np.mean(v,axis=0)
            summary[split][mode+"_"+rule]={"utility":ci(x[:,0]),"success":ci(x[:,1])}
        for rule in ("expectation","mean_endpoint"):
            x=np.mean(primary["history",rule],axis=0)-np.mean(primary["blind",rule],axis=0)
            summary[split]["history_minus_blind_"+rule]={"utility":ci(x[:,0]),"success":ci(x[:,1])}
        x=np.mean(primary["history","expectation"],axis=0)-np.mean(primary["history","mean_endpoint"],axis=0)
        summary[split]["expectation_minus_mean_history"]={"utility":ci(x[:,0]),"success":ci(x[:,1])}
        print(split,json.dumps(summary[split]),flush=True)
    (out/"records.json").write_text(json.dumps(records,allow_nan=False))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/"complete.json").write_text(json.dumps(dict(data_manifest_sha=DATA_SHA,
        records=len(records),status="retrospective_v3",numpy=np.__version__),indent=2))
if __name__=="__main__": main()
