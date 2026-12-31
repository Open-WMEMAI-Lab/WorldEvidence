"""Evaluate the frozen released LeWM Reacher checkpoint on matched ContextWorld cases with matched, swapped and repeated-query conditioning. Retain native action-block normalization and target encoding."""
import argparse, pathlib, hashlib, json, sys, importlib.util
from io import BytesIO
import numpy as np
from PIL import Image
import torch
import yaml
import lance
from transformers import ViTConfig, ViTModel
R=pathlib.Path(__file__).resolve().parent
BASE=R.parent/'pla05l/previous/WorldEvidence_PLA05IJK/pla05i'
CW=BASE/'upstream'
sys.path.insert(0,str(CW))
from contextworld.benchmarks.reacher_arm_mass_icl_score import reacher_arm_mass_prediction_metrics
def import_file(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
wm=R/'stablewm/stable_worldmodel/wm/lewm'
LeWM=import_file('native_lewm',wm/'lewm.py').LeWM
module=import_file('native_module',wm/'module.py')
def hash_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for s in iter(lambda:f.read(1<<20),b''):h.update(s)
 return h.hexdigest()
def model_hash(m):
 h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):
  h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def build():
 cfg=json.loads((R/'config.json').read_text())
 enc=cfg['encoder']
 # Exact tiny vit_hf config per publisher's stable_pretraining function.
 assert enc['size']=='tiny' and not enc['pretrained']
 encoder=ViTModel(ViTConfig(hidden_size=192,num_hidden_layers=12,num_attention_heads=3,intermediate_size=768, image_size=enc['image_size'],patch_size=enc['patch_size']),add_pooling_layer=False,use_mask_token=enc['use_mask_token'])
 encoder.config.interpolate_pos_encoding=True
 kw=lambda k:{x:y for x,y in cfg[k].items() if x!='_target_'}
 mlp=lambda k:module.MLP(**{x:y for x,y in kw(k).items() if x!='norm_fn'},norm_fn=torch.nn.BatchNorm1d)
 m=LeWM(encoder=encoder,predictor=module.Predictor(**kw('predictor')),action_encoder=module.Embedder(**kw('action_encoder')),projector=mlp('projector'),pred_proj=mlp('pred_proj'))
 ck=R/'weights.pt';assert hash_file(ck)=='eb70b1fd5409f8f81875d62f5ee5a20dd220a3128a477de66b5760f475f0f469'
 m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True);return m.eval().requires_grad_(False)
def load(split):
 p=BASE/'data/components/reacher-arm-mass'/split
 man={x['path']:x for x in (json.loads(s) for s in (CW/'contextworld/resources/manifest.jsonl').read_text().splitlines())}
 receipts=[]
 for f in sorted(p.rglob('*')):
  if f.is_file():
   key=str(f.relative_to(BASE/'data'));q=man[key];h=hash_file(f);assert h==q['sha256'] and f.stat().st_size==q['bytes'];receipts.append(q)
 tab=lance.dataset(str(p)).to_table(columns=['episode_idx','step_idx','pixels','action','pair_id','hidden_mode'])
 rows={k:tab[k].to_pylist() for k in tab.column_names};episodes={}
 for i,x in enumerate(rows['episode_idx']):episodes.setdefault(x,[]).append(i)
 pairs={}
 for inds in episodes.values():
  inds=sorted(inds,key=lambda i:rows['step_idx'][i]);assert [rows['step_idx'][i] for i in inds]==list(range(20))
  pid=rows['pair_id'][inds[0]];mode=rows['hidden_mode'][inds[0]]
  pix=np.stack([np.asarray(Image.open(BytesIO(rows['pixels'][inds[j]])).convert('RGB')) for j in [0,5,10,15]])
  a=np.asarray([rows['action'][i] for i in inds],np.float32).reshape(4,5,2)[:3]
  pairs.setdefault(pid,{})[mode]=(pix,a)
 out=[]
 for k,v in sorted(pairs.items()):
  assert set(v)=={'lighter','heavier'}
  l,h=v['lighter'],v['heavier'];assert np.array_equal(l[0][0],h[0][0]) and np.array_equal(l[0][2],h[0][2]);assert np.array_equal(l[1],h[1])
  out.append((k,l[0],h[0],l[1]))
 return out,receipts
def encode(m,imgs):
 x=torch.from_numpy(np.stack(imgs).copy()).permute(0,3,1,2).float()/255.
 x=(x-torch.tensor([.485,.456,.406]).reshape(1,3,1,1))/torch.tensor([.229,.224,.225]).reshape(1,3,1,1)
 return m.encode({'pixels':x[:,None]})['emb'][:,0]
@torch.inference_mode()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['development','test'],default='test');ap.add_argument('--count',type=int,default=256);ap.add_argument('--resume',action='store_true');ap.add_argument('--batchpairs',type=int,default=8);ap.add_argument('--threads',type=int,default=4);a=ap.parse_args()
 torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
 m=build();before=model_hash(m);print('native strict load OK',sum(p.numel() for p in m.parameters()),before,flush=True)
 data,receipt=load(a.split);assert len(data)==256
 # Deterministic prespecified SHA-256 pair-id selection if budget-constrained.
 data=sorted(data,key=lambda z:hashlib.sha256(z[0].encode()).hexdigest())[:a.count]
 rel=yaml.safe_load((CW/'configs/benchmark/reacher_arm_mass_icl_release_v1.yaml').read_text());norm=rel['evaluation']['action_normalization']
 mu=torch.tensor(norm['mean'],dtype=torch.float32);sd=torch.tensor(norm['std_population'],dtype=torch.float32)
 pred={k:[] for k in ['matched','swapped','repeated_query']};target=[];ids=[]
 if a.resume:
  d=np.load(R/f'{a.split}_predictions.npz'); prior=json.loads((R/f'{a.split}_results.json').read_text());assert prior['weights_sha256']==hash_file(R/'weights.pt') and prior['native_model_hash']==before
  ids=d['ids'].tolist();assert ids==[z[0] for z in data[:len(ids)]];target.append(d['targets']);[pred[k].append(d[k]) for k in pred];print('resume verified prior pairs',len(ids),flush=True)
 for i in range(len(ids),len(data),a.batchpairs):
  batch=data[i:i+a.batchpairs];img=[];act=[]
  for k,l,h,u in batch:
   ids.append(k);img.append([l[0],l[1],h[1],l[2],l[3],h[3]]);act.append(u)
  b=len(batch)
  e=torch.cat([encode(m,im) for im in np.array_split(np.array(img).reshape(-1,224,224,3),max(1,(6*b+15)//16))]).reshape(b,6,-1)
  h0=e[:,[0,1,3],:];h1=e[:,[0,2,3],:];repeat=e[:,3:4,:].expand(-1,3,-1)
  aa=((torch.from_numpy(np.asarray(act))-mu)/sd).reshape(b,3,10)
  # Native exact implementation: rollout uses cached frozen context embedding.
  def roll(z, pix):
   pixels=(torch.from_numpy(pix.copy()).permute(0,1,4,2,3).float()/255.-torch.tensor([.485,.456,.406]).reshape(1,1,3,1,1))/torch.tensor([.229,.224,.225]).reshape(1,1,3,1,1)
   out=m.rollout({'pixels':pixels[:,None],'emb':z[:,None],'action_history':aa[:,None,:2]},aa[:,None,2:3],history_size=3)['predicted_emb']
   assert out.shape[:3]==(b,1,4);return out[:,0,-1]
  pixels=np.array(img);z0,z1,zr=roll(h0,pixels[:,[0,1,3]]),roll(h1,pixels[:,[0,2,3]]),roll(repeat,pixels[:,[3,3,3]])
  pred['matched'].append(torch.stack([z0,z1],1).numpy())
  pred['swapped'].append(torch.stack([z1,z0],1).numpy())
  pred['repeated_query'].append(torch.stack([zr,zr],1).numpy())
  target.append(e[:,[4,5],:].numpy())
  print('pairs',len(ids),flush=True)
 after=model_hash(m);assert before==after
 target=np.concatenate(target);pred={k:np.concatenate(v) for k,v in pred.items()}
 metrics={}
 for k,p in pred.items():
  met,_=reacher_arm_mass_prediction_metrics(pair_ids=tuple(ids),predicted_lighter=p[:,0],predicted_heavier=p[:,1],target_lighter=target[:,0],target_heavier=target[:,1]); metrics[k]=met
 np.savez_compressed(R/f'{a.split}_predictions.npz',ids=np.asarray(ids),targets=target,**pred)
 j={'split':a.split,'pairs':len(ids),'whole_split':len(ids)==256,'checkpoint':'quentinll/lewm-reacher','revision':'62adae4b71dc474ddf8f794c476ebfe737a743ca','weights_sha256':hash_file(R/'weights.pt'),'source_receipts':receipt,'native_model_hash':before,'stablewm_commit':'addbab40377da680dadbfbc90250fe749f6f57e3','parameters':sum(p.numel() for p in m.parameters()),'action_stats':norm,'results':metrics,'torch':torch.__version__,'latent_comparability':'native model encoder; absolute latent errors not cross-checkpoint-comparable'}
 (R/f'{a.split}_results.json').write_text(json.dumps(j,indent=2));print(json.dumps({k:{x:v[x] for x in ('correct_future_rate','correct_history_rate','latent_response')} for k,v in metrics.items()},indent=2))
if __name__=='__main__':main()
