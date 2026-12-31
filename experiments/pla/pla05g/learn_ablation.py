import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import pathlib,json, numpy as np, torch, itertools
from torch import nn
from sklearn.linear_model import Ridge
R=pathlib.Path(__file__).resolve().parent
torch.set_num_threads(1)
p=json.loads((R/'learning_protocol.json').read_text());sel=json.loads((R/'selection.json').read_text())
rows=[(g['context'],r) for g in sel for r in g['samples']]
data=[]; raw=[]; fixed=[]
for c,r in rows:
 i=r['sample_id']
 with np.load(R/'data'/r['path'],allow_pickle=False) as f:
  data.append((f['observation.state'],f['future_actions']))
 for path,dest in [('replay',raw),('replay_refresh',fixed)]:
  with np.load(R/'results'/path/f'{i:05d}.npz',allow_pickle=False) as f: dest.append(f['q'])
q=np.stack([x[0] for x in data]);a=np.stack([x[1] for x in data])
raw=np.stack(raw);fixed=np.stack(fixed); tid=np.array([c['task_id'] for c,r in rows])
train=np.isin(tid,p['train_tasks']);dev=np.isin(tid,p['validation_tasks']);test=np.isin(tid,p['test_tasks'])
assert (train.sum(),dev.sum(),test.sum())==(54,18,18)
parents=np.array([c['parent_id'] for c,r in rows]);assert not(set(parents[train])&set(parents[test])) and not(set(parents[dev])&set(parents[test]))
initial=q[:,0];avg=initial[train].mean(0);std=np.maximum(initial[train].std(0),1e-3)
initial_norm=(initial-avg)/std
X=torch.tensor(np.concatenate([a,np.repeat(initial_norm[:,None,:],128,axis=1)],axis=-1),dtype=torch.float32)
ref=q[:,1:,:3];base=q[:,0,None,:3];scale=max(float((ref[train]-base[train]).std()),1e-3)
class Model(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(15,32,batch_first=True);self.out=nn.Linear(32,3)
 def forward(self,x):return self.out(self.gru(x)[0])
out=R/'results/learning';out.mkdir(exist_ok=True);pred={};losses={}
for name,label in [('source',q),('raw_replay',raw),('refresh_replay',fixed)]:
 for seed in p['seeds']:
  torch.manual_seed(seed);model=Model();opt=torch.optim.AdamW(model.parameters(),lr=.003)
  target=torch.tensor((label[:,1:,:3]-base)/scale,dtype=torch.float32)
  hist=[]
  for ep in range(120):
   opt.zero_grad(set_to_none=True);loss=(model(X[train])-target[train]).square().mean();loss.backward();opt.step();hist.append(float(loss.detach()))
  with torch.no_grad(): y=model(X).numpy()*scale+base
  key=f'{name}_{seed}';pred[key]=y;losses[key]=hist
  torch.save(model.state_dict(),out/f'{key}.pt');print(key,hist[-1],flush=True)
# ridge on identical source target. Feature vectors do not expose future actions beyond H.
prefix=np.cumsum(a,axis=1)
Xr=np.concatenate([np.repeat(initial_norm[:,None,:],128,axis=1),a,prefix/np.arange(1,129)[None,:,None],np.broadcast_to(np.arange(1,129,dtype=np.float32)[None,:,None]/128,(len(a),128,1))],axis=-1)
ridge=Ridge(alpha=1).fit(Xr[train].reshape(-1,Xr.shape[-1]),(ref[train]-base[train]).reshape(-1,3))
pred['ridge']=ridge.predict(Xr.reshape(-1,Xr.shape[-1])).reshape(ref.shape)+base
pred['persistence']=np.broadcast_to(base,ref.shape).copy()
np.savez_compressed(out/'data_and_predictions.npz',q=q,actions=a,raw=raw,refresh=fixed,task=tid,parent=parents,context=np.array([c['context_id'] for c,r in rows]),sample=np.array([r['sample_id'] for c,r in rows]),train=train,dev=dev,test=test,**pred)
np.savez(out/'ridge.npz',coef=ridge.coef_,intercept=ridge.intercept_)
(out/'losses.json').write_text(json.dumps(losses))
results=[]
for k,y in pred.items():
 for split,mask in [('train',train),('dev',dev),('test',test)]:
  for h in [16,32,64,128]:
   e=np.linalg.norm(y[:,h-1]-ref[:,h-1],axis=-1)
   regrets=[];idx=np.where(mask)[0]
   for i in idx[::3]:
    vi=np.arange(i,i+3);actual=ref[vi,h-1];predicted=y[vi,h-1]
    costs=np.linalg.norm(predicted[:,None,:]-actual[None,:,:],axis=-1)
    choice=costs.argmin(axis=0);regret=np.linalg.norm(actual[choice]-actual,axis=-1)
    regrets.append(float(regret.mean()))
   results.append({'model':k,'split':split,'horizon':h,'mae_m':float(e[mask].mean()),'context_regret_m':regrets,'mean_regret_m':float(np.mean(regrets))})
(out/'metrics.json').write_text(json.dumps(results,indent=2))
for r in results:
 if r['split']=='test' and r['horizon']==128: print(r['model'],r['mae_m'],r['mean_regret_m'],flush=True)
