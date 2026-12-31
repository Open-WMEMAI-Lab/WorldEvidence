from pathlib import Path
import sys,json,importlib.util,av,torch,numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as transforms
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'le-wm'))
from jepa import JEPA
from module import ARPredictor, Embedder, MLP
spec=importlib.util.spec_from_file_location("author_vit_utils",P/'stable-pretraining/stable_pretraining/backbone/utils.py')
u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
cfg=json.loads((P/'lewm_ckpt/config.json').read_text())
def c(k):return {a:b for a,b in cfg[k].items() if a!='_target_'}
enc=u.vit_hf(**c('encoder'))
def mlp(k):return MLP(input_dim=cfg[k]['input_dim'],output_dim=cfg[k]['output_dim'],hidden_dim=cfg[k]['hidden_dim'],norm_fn=torch.nn.BatchNorm1d)
m=JEPA(enc,ARPredictor(**c('predictor')),Embedder(**c('action_encoder')),mlp('projector'),mlp('pred_proj'))
sd=torch.load(P/'lewm_ckpt/weights.pt',map_location='cpu',weights_only=True)
m.load_state_dict(sd,strict=True);m.eval()
torch.set_num_threads(3)
d=np.load(P/'data_features.npz');ep=d['episode'];ix=np.sort(np.concatenate([np.flatnonzero(ep==e)[np.linspace(0,(ep==e).sum()-1,5,dtype=int)] for e in np.unique(ep)]))
selected=set(ix.tolist());frames=[]
for i,f in enumerate(av.open(str(P/'data/file-000.mp4')).decode(video=0)):
 if i in selected:frames.append(f.to_ndarray(format='rgb24'))
assert len(frames)==len(ix)
x=torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float()/255
mean=torch.tensor([.485,.456,.406])[None,:,None,None];std=torch.tensor([.229,.224,.225])[None,:,None,None]
latent={};rgb={}
with torch.inference_mode():
 for key,fac in [('clean',1.),('contrast',.85)]:
  z=[]
  for j in range(0,len(x),16):
   t=transforms.Resize(224,antialias=True)((x[j:j+16]*fac-mean)/std)
   z.append(m.encode({'pixels':t[:,None]})['emb'][:,0].numpy())
  latent[key]=np.concatenate(z)
  rgb[key]=transforms.Resize(16,antialias=True)(x*fac).reshape(len(x),-1).numpy()
  print(key,latent[key].shape,flush=True)
tr=np.isin(ep[ix],d['train']);te=np.isin(ep[ix],d['test'])
results=[]
for k,f in [('lewm',latent),('rgb_lowres',rgb)]:
 for target in ['state','gray']:
  y=d[target][ix]
  model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(f['clean'][tr],y[tr])
  row={'model':k,'target':target}
  for condition in f:
   pred=model.predict(f[condition][te]);row[condition]=float(np.mean((pred-y[te])**2))
   np.savez_compressed(P/f'lewm_{k}_{target}_{condition}.npz',idx=ix[te],pred=pred,target=y[te])
  results.append(row)
np.savez_compressed(P/'lewm_features.npz',ix=ix,clean=latent['clean'],contrast=latent['contrast'])
(P/'lewm_summary.json').write_text(json.dumps(dict(parameters=sum(p.numel() for p in m.parameters()),strict_state_dict_keys=len(sd),frames=len(ix),train=int(tr.sum()),test=int(te.sum()),mean_latent_contrast_mse=float(np.mean((latent['clean'][te]-latent['contrast'][te])**2)),results=results),indent=2))
print((P/'lewm_summary.json').read_text())
