import json,time,hashlib,csv
from pathlib import Path
import numpy as np, torch
from learners import Predictor,adapt_head,fit_ridge
from data_ops import H,P,load,data_arrays,target,feature,digest
def tensor(x):return torch.from_numpy(np.asarray(x,dtype=np.float32).copy())
def main():
 assert not (H/'data'/'test').exists()
 assert digest(H/'selection.json')==(H/'selection.json.sha256').read_text().split()[0]
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 start=time.perf_counter();ds=load('train');de=load('development');x,y=data_arrays(ds)
 xm=x.mean(0);xs=x.std(0);ym=y.mean(0);ys=y.std(0);xs=np.maximum(xs,1e-6);ys=np.maximum(ys,1e-6)
 xn=(x-xm)/xs;yn=(y-ym)/ys;X=tensor(xn);Y=tensor(yn)
 out=H/'models';out.mkdir(exist_ok=True)
 np.savez(out/'normalization.npz',xm=xm,xs=xs,ym=ym,ys=ys)
 fitlogs=[];dev_scores={};lr_grid=[.01,.05,.1];total_batches=0
 # dev rows per (context,regime,support candidate); same query menu for all support probes
 DXs=[];DYs=[];DXq=[];DYq=[]
 for d in de:
  sx=feature(d,'support');qx=feature(d,'query');sy=target(d,'support');qy=target(d,'query')
  for r in range(len(d['codes'])):
   for a in range(8):DXs.append(sx[a]);DYs.append(sy[r,a]);DXq.append(qx);DYq.append(qy[r])
 DXs=tensor((np.array(DXs)-xm)/xs);DYs=tensor((np.array(DYs)-ym)/ys);DXq=tensor((np.array(DXq)-xm)/xs);DYq=tensor((np.array(DYq)-ym)/ys)
 for seed in P['seeds']['model']:
  torch.manual_seed(seed);g=torch.Generator().manual_seed(seed);m=Predictor();opt=torch.optim.AdamW(m.parameters(),lr=.001);t=time.perf_counter()
  for ep in range(100):
   idx=torch.randperm(len(X),generator=g);losses=[]
   for batch in idx.split(128):
    opt.zero_grad(set_to_none=True);loss=(m(X[batch])-Y[batch]).square().mean();loss.backward();opt.step();losses.append(float(loss.detach()));total_batches+=1
   fitlogs.append(dict(seed=seed,epoch=ep+1,train_mse=float(np.mean(losses)),batches=len(losses)))
   if ep%20==19:print('train',seed,ep+1,fitlogs[-1]['train_mse'],flush=True)
  torch.save(m.state_dict(),out/f'mlp_{seed}.pt')
  m.eval()
  with torch.no_grad():hq=m.encoder(DXq);hs=m.encoder(DXs)[:,None,:]
  vals={}
  for lr in lr_grid:
   chunks=[]
   for k in range(0,len(hq),128):
    pred=adapt_head(m,hq[k:k+128],hs[k:k+128],DYs[k:k+128,None,:],lr)
    chunks.append((pred-DYq[k:k+128]).square().mean((1,2)).numpy())
   vals[str(lr)]=float(np.concatenate(chunks).mean())
  dev_scores[str(seed)]={'mse':vals,'seconds':time.perf_counter()-t};print('dev',seed,vals,flush=True)
 lr=min(lr_grid,key=lambda x:(np.mean([v['mse'][str(x)] for v in dev_scores.values()]),x))
 poly,w,inv,A,xty,parity=fit_ridge(xn,yn)
 np.savez(out/'ridge.npz',W=w,inv=inv,A=A,xty=xty,powers=poly.powers_)
 with (H/'training_log.csv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(fitlogs[0]));writer.writeheader();writer.writerows(fitlogs)
 receipt={'protocol_sha256':digest(H/'protocol.json'),'selection_sha256':digest(H/'selection.json'),'train_contexts':len(ds),'train_samples':len(x),'dev_contexts':len(de),'dev_rows_per_lr':len(DXs),'torch':torch.__version__,'device':'cpu','parameter_count':sum(p.numel() for p in m.parameters()),'training_updates':total_batches,'epochs_per_seed':100,'selected_lr':lr,'dev_scores':dev_scores,'ridge_refit_parity_max_abs':parity,'train_data_sha256':{str(int(d['seed'])):digest(H/'data/train'/f"{int(d['seed'])}.npz") for d in ds},'model_sha256':{p.name:digest(p) for p in sorted(out.iterdir())},'seconds':time.perf_counter()-start}
 f=H/'training_receipt.json';f.write_text(json.dumps(receipt,indent=2)+'\n');(H/'training_receipt.json.sha256').write_text(digest(f)+'  training_receipt.json\n')
 print({k:v for k,v in receipt.items() if k not in ['train_data_sha256','model_sha256']},flush=True)
if __name__=='__main__':main()
