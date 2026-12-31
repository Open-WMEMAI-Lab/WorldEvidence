"""Evaluate a frozen visual-latent readout on simulated block translations."""
import argparse,csv,json,os,time
from pathlib import Path
import numpy as np
from native_pilot import load_native,context,prepare
def gather(wm,pre,cfg,seed,n,device):
    import torch
    rng=np.random.default_rng(seed);X=[];Y=[]
    for i in range(n):
        c=context(cfg,rng)
        # deduplicate repeated prefix: retain support frames, one query prefix, all endpoints.
        records=list(c["history"])
        for b in c["branches"].values():
            records.append(b["current"])
            records.extend(b["queries"])
        imgs=[];props=[];ys=[]
        for r in records:
            stride=cfg["frameskip"];imgs.extend(r["visual"][::stride]);props.extend(r["proprio"][::stride]);ys.extend(r["state"][::stride,2:4])
        # Deduplicate exact visual/state pairs per context (candidate shared prefixes).
        keep=[];seen=set()
        for j,(im,y) in enumerate(zip(imgs,ys)):
            k=im.tobytes()+np.asarray(y).tobytes()
            if k not in seen:seen.add(k);keep.append(j)
        with torch.no_grad():
            for start in range(0,len(keep),16):
                ii=keep[start:start+16]
                obs=pre.transform_obs({"visual":np.stack([imgs[j] for j in ii])[None],
                                      "proprio":np.stack([props[j] for j in ii])[None]})
                obs={k:v.float().to(device) for k,v in obs.items()}
                z=wm.encode_obs(obs)["visual"][0].flatten(1)
                X.extend(z.cpu().numpy());Y.extend([ys[j] for j in ii])
        print("readout context",seed,i+1,"/",n,flush=True)
    return np.asarray(X,dtype=np.float64),np.asarray(Y,dtype=np.float64)
def fit(X,Y,alpha,floor):
    mu=X.mean(0);scale=np.maximum(X.std(0),floor);Z=(X-mu)/scale
    ym=Y.mean(0);w=np.linalg.solve(Z.T@Z+alpha*np.eye(Z.shape[1]),Z.T@(Y-ym))
    return mu,scale,ym,w
def predict(z,model):
    mu,scale,ym,w=model
    return (z-mu)/scale@w+ym
def error(p,y):return float(np.mean((p-y)**2))
def pair_effect(p,y):
    i,j=np.triu_indices(len(y),1);return error(p[i]-p[j],y[i]-y[j])
def run(source,checkpoint,train_cfg,cfg,rcfg,root,device,threads):
    import torch
    torch.set_num_threads(threads)
    wm,pre,_,meta=load_native(source,checkpoint,train_cfg,cfg,device)
    X,Y=gather(wm,pre,cfg,rcfg["train_seed"],rcfg["train_contexts"],device)
    V,T=gather(wm,pre,cfg,rcfg["validation_seed"],rcfg["validation_contexts"],device)
    model=fit(X,Y,rcfg["ridge_alpha"],rcfg["feature_std_floor"])
    d=X.shape[-1]
    np.savez_compressed(root/"physical_readout_train_val.npz",train_X=X,train_Y=Y,val_X=V,val_Y=T,mu=model[0],scale=model[1],ym=model[2],weights=model[3])
    data=np.load(root/"test_native_evidence.npz",allow_pickle=False);rows=[]
    for i in range(cfg["contexts"]["test"]):
        for branch in ("R","D"):
            y=data[f"c{i}_{branch}_states"][:,-1,2:4]
            true_z=data[f"c{i}_{branch}_frozen_target"][:,:d]
            model_ceiling=predict(true_z,model)
            for arm in cfg["arms"]:
                if arm=="default_encoder_current":continue
                z=data[f"c{i}_{branch}_{arm}_pred"][:,:d];p=predict(z,model)
                rows.append(dict(context=i,branch=branch,arm=arm,block_endpoint_mse_px2=error(p,y),
                                 block_effect_mse_px2=pair_effect(p,y),true_latent_endpoint_mse_px2=error(model_ceiling,y),
                                 true_latent_effect_mse_px2=pair_effect(model_ceiling,y)))
    with (root/"test_physical_readout.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    receipt={"train_contexts":rcfg["train_contexts"],"validation_contexts":rcfg["validation_contexts"],"train_observations":len(X),"validation_observations":len(V),"train_mse_px2":error(predict(X,model),Y),"validation_mse_px2":error(predict(V,model),T),"feature_dim":d,"model":meta}
    (root/"physical_readout_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt["validation_mse_px2"],"validation MSE")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True);p.add_argument("--train-config",type=Path,required=True);p.add_argument("--root",type=Path,required=True);p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();here=Path(__file__).parent
    run(a.source,a.checkpoint,a.train_config,json.loads((here/"protocol.json").read_text()),json.loads((here/"readout_protocol.json").read_text()),a.root,a.device,a.threads)
