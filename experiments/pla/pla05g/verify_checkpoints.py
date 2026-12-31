import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1'
import pathlib,numpy as np,torch,json
from torch import nn
R=pathlib.Path(__file__).resolve().parent;torch.set_num_threads(1)
class Model(nn.Module):
 def __init__(self):super().__init__();self.gru=nn.GRU(15,32,batch_first=True);self.out=nn.Linear(32,3)
 def forward(self,x):return self.out(self.gru(x)[0])
d=R/'results/learning'
with np.load(d/'data_and_predictions.npz') as f:
 q=f['q'];a=f['actions'];train=f['train'];initial=q[:,0]
 norm=(initial-initial[train].mean(0))/np.maximum(initial[train].std(0),1e-3)
 x=torch.tensor(np.concatenate([a,np.repeat(norm[:,None,:],128,axis=1)],axis=-1),dtype=torch.float32)
 base=q[:,0,None,:3];scale=max(float((q[:,1:,:3][train]-base[train]).std()),1e-3)
 receipt=[]
 for p in sorted(d.glob('*.pt')):
  m=Model();m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True);m.eval()
  with torch.no_grad():y=m(x).numpy()*scale+base
  np.testing.assert_allclose(y,f[p.stem],rtol=1e-6,atol=1e-7)
  receipt.append({'checkpoint':p.name,'parameters':sum(z.numel() for z in m.parameters()),'max_abs_error':float(np.max(np.abs(y-f[p.stem]))),'exact':bool(np.array_equal(y,f[p.stem]))})
(R/'results/checkpoint_verification.json').write_text(json.dumps(receipt,indent=2))
print('Loaded/recomputed',len(receipt),'checkpoints; exact',sum(x['exact'] for x in receipt))
