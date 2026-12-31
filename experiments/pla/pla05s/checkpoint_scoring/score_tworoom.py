"""Frozen author checkpoint inference on shared, actually executed TwoRoom candidate menu."""
import argparse, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
ROOT=Path(__file__).parent.resolve()
LEWM_SHA='566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd'
GAWM_SHA='fad66d19c888b01a483d1571d967aa5c67c6c69d1d11a563bea2d1c5e5bc19a4'
GAWM_GLOBALS = ['transformers.models.vit.modeling_vit.ViTLayer','transformers.models.vit.modeling_vit.ViTPatchEmbeddings','transformers.models.vit.modeling_vit.ViTMLP','torch.nn.modules.activation.Softmax','torch.nn.modules.linear.Linear','module.Attention','transformers.models.vit.modeling_vit.ViTAttention','jepa.JEPA','module.ConditionalBlock','module.FeedForward','transformers.models.vit.modeling_vit.ViTEmbeddings','transformers.activations.GELUActivation','module.ARPredictor','module.Embedder','torch.nn.modules.conv.Conv2d','module.MLP','torch.nn.modules.batchnorm.BatchNorm1d','torch.nn.modules.container.ModuleList','torch._C._nn.gelu','torch.nn.modules.activation.GELU','torch.nn.modules.normalization.LayerNorm','module.Transformer','torch.nn.modules.container.Sequential','torch.nn.modules.dropout.Dropout','torch.nn.modules.activation.SiLU','torch.nn.modules.linear.Identity','transformers.models.vit.configuration_vit.ViTConfig','transformers.models.vit.modeling_vit.ViTModel','torch.nn.modules.conv.Conv1d','module.StateProbe']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frozen(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def model(which):
 if which=='LeWM':
  from transformers import ViTConfig,ViTModel
  sys.path.insert(0,str(ROOT/'source/lewm'))
  from lewm import LeWM
  import module as M
  cfg=json.loads((ROOT/'weights/lewm_config.json').read_text());enc=cfg['encoder']; assert enc['size']=='tiny'
  encoder=ViTModel(ViTConfig(hidden_size=192,num_hidden_layers=12,num_attention_heads=3,intermediate_size=768,image_size=enc['image_size'],patch_size=enc['patch_size']),add_pooling_layer=False,use_mask_token=enc['use_mask_token']);encoder.config.interpolate_pos_encoding=True
  kw=lambda k:{a:b for a,b in cfg[k].items() if a!='_target_'}
  mlp=lambda k:M.MLP(**{a:b for a,b in kw(k).items() if a!='norm_fn'},norm_fn=torch.nn.BatchNorm1d)
  m=LeWM(encoder,M.Predictor(**kw('predictor')),M.Embedder(**kw('action_encoder')),mlp('projector'),mlp('pred_proj'))
  f=ROOT/'weights/lewm.pt';assert sha(f)==LEWM_SHA
  m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
 else:
  sys.path.insert(0,str(ROOT/'source/gawm'))
  f=ROOT/'weights/gawm.ckpt';assert sha(f)==GAWM_SHA
  names=torch.serialization.get_unsafe_globals_in_checkpoint(f)
  # Subset of previously inspected explicit native architecture classes; no dynamic arbitrary trust.
  assert set(names)<=set(GAWM_GLOBALS),set(names)-set(GAWM_GLOBALS)
  objects=[]
  for dotted in names:
   mod,name=dotted.rsplit('.',1);objects.append(getattr(importlib.import_module(mod),name))
  with torch.serialization.safe_globals(objects):
   m=torch.load(f,map_location='cpu',weights_only=True)
  assert type(m).__module__=='jepa'
 return m.eval().requires_grad_(False)
@torch.inference_mode()
def encode(m,pixels):
 # Use exact pretrained ImageNet RGB transform, preserve author 224px input.
 assert pixels.ndim==4 and pixels.shape[1:]==(224,224,3) and pixels.dtype==np.uint8,pixels.shape
 p=torch.from_numpy(pixels.copy()).permute(0,3,1,2).float()/255.
 p=(p-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
 return m.encode({'pixels':p[None]})['emb'][0].detach()
def pack(raw,mu,sd):return (torch.as_tensor(raw,dtype=torch.float32).flatten(-2)-mu)/sd
def pred(m,zh,uh):return m.predict(zh,m.action_encoder(uh))[:,-1]
@torch.inference_mode()
def run(args):
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 m=model(args.model);h0=frozen(m);print('verified frozen author model',args.model,sum(p.numel() for p in m.parameters()),h0,flush=True)
 if args.qualify:return
 d=np.load(args.branches,allow_pickle=False)
 print('source fields',[(k,d[k].shape) for k in d.files],flush=True)
 stats=json.loads((ROOT.parent/'figure_r/preplay_reacher/data/action_scalers_and_stats.json').read_text())['tworoom']
 mu=torch.tensor(stats['action_mean'],dtype=torch.float32).repeat(5);sd=torch.tensor(stats['action_scale'],dtype=torch.float32).repeat(5);zero=pack(np.zeros((5,2)),mu,sd)
 assert d['errors'].shape==(8,25)
 scores=[];results=[]
 for i,idx in enumerate(d['ids']):
  z=encode(m,d['pixels'][i]);zg=encode(m,d['goals'][i:i+1])[0]
  rawprobes=d['probes'][i] if d['probes'].ndim==4 else d['probes']
  a=pack(rawprobes,mu,sd);bank=pack(d['bank'][i],mu,sd)
  assert z.shape[0]==3 and a.shape==(2,10) and bank.shape==(25,5,10)
  p0=pred(m,torch.stack([z[0],z[0],z[0]])[None],torch.stack([zero,zero,a[0]])[None])[0]
  p1=pred(m,torch.stack([z[0],z[0],z[1]])[None],torch.stack([zero,a[0],a[1]])[None])[0]
  p=torch.stack([p0-z[0],p1-z[1]]);y=torch.stack([z[1]-z[0],z[2]-z[1]])
  gain=float(torch.clamp((p*y).sum()/((p*p).sum()+1e-8),.25,1.5))
  actual=d['errors'][i];assert np.isfinite(actual).all()
  for method,alpha in [('native_latent',1.),('observed_gain_latent',gain)]:
   zh=z[None].expand(25,-1,-1).clone();uh=a[None].expand(25,-1,-1).clone()
   for step in range(5):
    u=torch.cat([uh,bank[:,step:step+1]],dim=1);q=pred(m,zh,u)
    q=zh[:,-1]+alpha*(q-zh[:,-1]);zh=torch.cat([zh[:,1:],q[:,None]],dim=1);uh=u[:,1:]
   costs=[(method,(zh[:,-1]-zg).square().mean(-1))]
   if args.model=='GAWM':
    phys=m.decode_state(zh[:,-1]);goal=m.decode_state(zg[None])
    assert phys.shape[0]==25 and goal.shape[0]==1 and phys.shape[1:]==goal.shape[1:]
    costs.append((method.replace('latent','author_state'),(phys-goal).square().sum(-1)))
   for met,cost in costs:
    sc=cost.cpu().numpy();assert np.isfinite(sc).all();chosen=int(np.argmin(sc));oracle=int(np.argmin(actual))
    row={'model':args.model,'method':met,'task':int(idx),'gain':gain,'chosen':chosen,'best':oracle,'terminal_error_source_units':float(actual[chosen]),'regret_source_units':float(actual[chosen]-actual[oracle]),'oracle_error_source_units':float(actual[oracle]),'success_lt16px':bool(actual[chosen]<16),'spearman_rho':float(spearmanr(sc,actual).statistic)}
    assert np.isfinite(row['spearman_rho'])
    scores.append(sc);results.append(row);print(row,flush=True)
 assert frozen(m)==h0
 (ROOT/f'{args.model}_case_results.json').write_text(json.dumps(results,indent=2));np.save(ROOT/f'{args.model}_candidate_scores.npy',np.asarray(scores))
 summary={'model':args.model,'checkpoint_sha256':LEWM_SHA if args.model=='LeWM' else GAWM_SHA,'frozen_state_sha256':h0,'branch_sha256':sha(Path(args.branches)),'source_units':'Euclidean terminal position error px, criterion <16px; no hardware or full CEM claim','methods':{}}
 rng=np.random.default_rng(20261225);boot=rng.integers(0,len(d['ids']),(20000,len(d['ids'])))
 for meth in sorted({r['method'] for r in results}):
  rr=[r for r in results if r['method']==meth]
  summary['methods'][meth]={k:float(np.mean([r[k] for r in rr])) for k in ['terminal_error_source_units','regret_source_units','oracle_error_source_units','spearman_rho']}
  summary['methods'][meth]['success_count_lt16px']=int(sum(r['success_lt16px'] for r in rr))
 for typ in ('latent','author_state') if args.model=='GAWM' else ('latent',):
  b=np.array([r['regret_source_units'] for r in results if r['method']==f'native_{typ}']);g=np.array([r['regret_source_units'] for r in results if r['method']==f'observed_gain_{typ}']);dif=b-g
  summary[f'paired_regret_reduction_{typ}']={'mean':float(dif.mean()),'ci95':np.quantile(dif[boot].mean(1),[.025,.975]).tolist(),'improved':int(sum(dif>1e-12)),'worsened':int(sum(dif< -1e-12))}
 (ROOT/f'{args.model}_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('model',choices=['LeWM','GAWM']);p.add_argument('--branches',default=str(ROOT.parent/'fourth_tworoom/shared_branches.npz'));p.add_argument('--qualify',action='store_true');run(p.parse_args())
