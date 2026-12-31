"""Train a reference state-space memory predictor on native PushObj trajectories.
Predict block displacement from observed transitions using privileged physical state."""
import argparse,json,math,os,sys,time
from pathlib import Path
import numpy as np
os.environ.setdefault("SDL_VIDEODRIVER","dummy");os.environ.setdefault("SDL_AUDIODRIVER","dummy");os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT","1")
HERE=Path(__file__).parent;P=json.loads((HERE/"memory_protocol.json").read_text())
def state_feature(s,shape):
    s=np.asarray(s)
    # relative agent to block, object pose relative to workspace, angle, velocity, shape
    j=np.array([1.,0.] if shape=="T" else [0.,1.],np.float32)
    return np.r_[((s[:2]-s[2:4])/100), ((s[2:4]-256)/256),np.sin(s[4]),np.cos(s[4]),s[5:7]/100,j].astype(np.float32)
def sim(shape,init,actions,mass,damp,seed):
    from env.pusht.pusht_env import PushTEnv
    e=PushTEnv(with_velocity=True,with_target=True,shape=shape,reset_to_state=init.copy(),damping=float(damp))
    try:
        e.seed(int(seed));o,s=e.reset();e.block.mass*=float(mass);e.block.moment*=float(mass)
        states=[s.copy()];ct=[]
        for a in actions:
            o,_,_,i=e.step(a);states.append(i["state"].copy());ct.append(i["n_contacts"])
        return np.stack(states),np.asarray(ct)
    finally:e.close()
def make(split,rng,N):
    S=[];Q=[];Y=[];raw_s=[];raw_q=[];raw_a=[];meta=[];contacts=[]
    n=P["support_steps"];q=P["query_steps"];angles=np.deg2rad(P["candidate_angles_degrees"]);A=P["candidate_norm"]*np.c_[np.cos(angles),np.sin(angles)]
    for i in range(N):
        shape=P["shapes"][i%2];cx,cy=rng.uniform(205,275,2);angle=rng.uniform(-.25,.25);off=rng.uniform(-9,9)
        seed=int(rng.integers(1,2**31-1))
        init=np.array([cx-64,cy+off,cx,cy,angle,0.,0.])
        support_init=init.copy();support_init[1]+=rng.uniform(-14,14)
        support_actions=np.tile([rng.uniform(.17,.23),rng.uniform(-.045,.045)],(n,1))
        for b,mechanism in enumerate(("A","B")):
            ran=P["mechanism_ranges"][mechanism];mass=rng.uniform(*ran["mass"]);damp=rng.uniform(*ran["damping"])
            st,ct=sim(shape,support_init,support_actions,mass,damp,seed)
            # observe consecutive (state, action, next physical state change) but never hidden factors.
            memory=np.stack([np.r_[state_feature(st[j],shape),support_actions[j],(st[j+1,:4]-st[j,:4])/100,((st[j+1,4]-st[j,4]+np.pi)%(2*np.pi)-np.pi),st[j+1,5:7]/100] for j in range(n)]).astype(np.float32)
            for k,a in enumerate(A):
                acts=np.tile(a,(q,1)).astype(np.float32)
                qs,qc=sim(shape,init,acts,mass,damp,seed)
                S.append(memory);Q.append(np.r_[state_feature(qs[0],shape),a].astype(np.float32));Y.append(((qs[-1,2:4]-qs[0,2:4])/100).astype(np.float32))
                raw_s.append(st);raw_q.append(qs);raw_a.append(acts);contacts.append([int(ct.sum()),int(qc.sum())]);meta.append([i,b,k,seed,mass,damp])
        print("DATA",split,i+1,N,flush=True)
    return dict(S=np.asarray(S),Q=np.asarray(Q),Y=np.asarray(Y),support_states=np.asarray(raw_s),query_states=np.asarray(raw_q),query_actions=np.asarray(raw_a),meta=np.asarray(meta),contacts=np.asarray(contacts))
def main():
    import torch
    from torch import nn
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,default=HERE/"results"/"memory");a=p.parse_args()
    torch.set_num_threads(1)
    import subprocess
    assert subprocess.check_output(["git","-C",str(a.source),"rev-parse","HEAD"],text=True).strip()=="51d8665b7978824bd218decab9e05ddb6eb1f47b"
    assert not subprocess.check_output(["git","-C",str(a.source),"status","--porcelain","--untracked-files=no"],text=True).strip()
    sys.path.insert(0,str(a.source.resolve()))
    a.out.mkdir(parents=True,exist_ok=True);data={}
    for split in ("train","val","test"):
        f=a.out/f"{split}_data.npz"
        if f.exists():
            with np.load(f,allow_pickle=False) as z:data[split]={k:z[k] for k in z.files}
        else:
            d=make(split,np.random.default_rng(P[f"{split}_seed"]),P[f"{split}_contexts"])
            np.savez_compressed(f,**d);data[split]=d
    class Model(nn.Module):
        def __init__(self,mode):
            super().__init__();self.mode=mode
            self.enc=nn.Sequential(nn.Linear(data["train"]["S"].shape[-1],48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
            self.pred=nn.Sequential(nn.Linear(24+data["train"]["Q"].shape[-1],64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
        def forward(self,s,q):
            z=self.enc(s).mean(1)
            if self.mode!="memory":z=torch.zeros_like(z)
            if self.mode=="action_only":q=torch.cat([torch.zeros_like(q[:,:-2]),q[:,-2:]],1)
            return self.pred(torch.cat([z,q],-1))
    def t(d,k):return torch.from_numpy(d[k]).float()
    models={};receipts={};train=data["train"];val=data["val"];test=data["test"]
    for mode in ("memory","state_only","action_only"):
        torch.manual_seed(P["network_seed"]);g=torch.Generator().manual_seed(P["network_seed"])
        model=Model(mode);opt=torch.optim.Adam(model.parameters(),lr=P["lr"]);best=None;logs=[]
        for ep in range(P["epochs"]):
            order=torch.randperm(len(train["Y"]),generator=g)
            model.train()
            for idx in order.split(P["batch_size"]):
                out=model(t(train,"S")[idx],t(train,"Q")[idx]);loss=((out-t(train,"Y")[idx])**2).mean();opt.zero_grad();loss.backward();opt.step()
            model.eval()
            with torch.no_grad():v=float(((model(t(val,"S"),t(val,"Q"))-t(val,"Y"))**2).mean())
            logs.append(v*10000)
            if best is None or v<best[0]:best=(v,ep,{k:x.detach().clone() for k,x in model.state_dict().items()})
        model.load_state_dict(best[2]);models[mode]=model.eval();torch.save(best[2],a.out/f"{mode}_weights.pt")
        receipts[mode]={"validation_best_epoch":best[1]+1,"validation_mse_px2":best[0]*10000,"validation_curve_px2":logs,"parameters":sum(x.numel() for x in model.parameters())}
    s=t(test,"S");q=t(test,"Q");truth=test["Y"]*100
    idx=np.arange(len(truth)).reshape(-1,2,5)[:,::-1,:].reshape(-1).copy()
    with torch.no_grad():
        preds={m:(model(s,q).numpy()*100) for m,model in models.items()}
        preds["crossed_memory"]=models["memory"](s[idx],q).numpy()*100
        preds["zero_displacement"]=np.zeros_like(truth)
    np.savez_compressed(a.out/"predictions.npz",truth=truth,**preds)
    def effect(x,y):
        i,j=np.triu_indices(5,1);return float(np.mean(((x[i]-x[j])-(y[i]-y[j]))**2))
    rows=[]
    for mode,x in preds.items():
        for c in range(P["test_contexts"]):
            for b in range(2):
                ids=np.where((test["meta"][:,0]==c)&(test["meta"][:,1]==b))[0];assert len(ids)==5
                rows.append({"context":c,"branch":"AB"[b],"arm":mode,"endpoint_mse_px2":float(np.mean((x[ids]-truth[ids])**2)),"effect_mse_px2":effect(x[ids],truth[ids]),"mean_contact_points":float(test["contacts"][ids,1].mean())})
    import csv
    with (a.out/"metrics.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    stats={"split_sizes":{s:len(d["Y"]) for s,d in data.items()},"fit":receipts,"means":{m:{k:float(np.mean([r[k] for r in rows if r["arm"]==m])) for k in ["endpoint_mse_px2","effect_mse_px2"]} for m in preds},"scope":P["scope"]}
    (a.out/"receipt.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n");print("RESULTS",json.dumps(stats["means"]),flush=True)
if __name__=="__main__":main()
