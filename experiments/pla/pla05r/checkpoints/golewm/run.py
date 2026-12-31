"""Evaluate the frozen GOLeWM Cube checkpoint on ContextWorld pairs with a separate residual head calibrated on training and development data."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import pathlib,sys,hashlib,json,functools,importlib,argparse
import numpy as np
import torch
from PIL import Image
from io import BytesIO
from scipy.linalg import solve
from lance.file import LanceFileReader
R=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
torch.set_num_threads(2);torch.set_num_interop_threads(1)
TASK='cube_gripper_carry';N=32
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inst(q):
 if isinstance(q,list):return [inst(x) for x in q]
 if not isinstance(q,dict):return q
 if '_target_' not in q:return {k:inst(v) for k,v in q.items()}
 k=q['_target_'];mod,attr=k.rsplit('.',1);f=getattr(importlib.import_module(mod),attr)
 args={k:inst(v) for k,v in q.items() if not k.startswith('_')}
 return functools.partial(f,**args) if q.get('_partial_',False) else f(**args)
def model():
 ck=R/'checkpoint';m=inst(json.load(open(ck/'config.json')))
 sd=torch.load(ck/'weights_epoch_10.pt',map_location='cpu',weights_only=True)
 if 'state_dict' in sd:sd=sd['state_dict']
 if any(k.startswith('model.') for k in sd):sd={k.removeprefix('model.'):v for k,v in sd.items()}
 ret=m.load_state_dict(sd,strict=True)
 assert not ret.missing_keys and not ret.unexpected_keys
 m.eval().requires_grad_(False);m.interpolate_pos_encoding=True
 rec=dict(weights_sha256=digest(ck/'weights_epoch_10.pt'),checkpoint_keys=len(sd),model_params=sum(p.numel() for p in m.parameters()),torch_version=torch.__version__,missing_keys=ret.missing_keys,unexpected_keys=ret.unexpected_keys)
 (R/'checkpoint_load.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)
 return m
def data(split):
 rows=json.loads((R/'cw_selected_manifest.json').read_text());row=next(x for x in rows if x['split']==split);p=R/'data'/row['path'];assert p.stat().st_size==row['bytes'] and digest(p)==row['sha256']
 tab=LanceFileReader(str(p)).read_all().to_table();cols=['episode_idx','model_step_idx','pixels','action_block','pair_id','hidden_mode'];d={k:tab[k].to_pylist() for k in cols}
 ix={}
 for i,e in enumerate(d['episode_idx']):ix.setdefault(e,[]).append(i)
 pairs={}
 for rr in ix.values():
  rr=sorted(rr,key=lambda i:d['model_step_idx'][i]);assert [d['model_step_idx'][i] for i in rr]==list(range(4))
  p=d['pair_id'][rr[0]];k=d['hidden_mode'][rr[0]];assert all(d['pair_id'][i]==p and d['hidden_mode'][i]==k for i in rr)
  pairs.setdefault(p,{})[k]=rr
 ids=[];pix=[];a=[];h=[]
 for pid,p in sorted(pairs.items())[:N]:
  rr=[p[k] for k in sorted(p)];assert len(rr)==2
  ims=np.stack([[np.asarray(Image.open(BytesIO(d['pixels'][i])).convert('RGB')) for i in x] for x in rr])
  ac=np.stack([[d['action_block'][i] for i in x] for x in rr]).reshape(2,4,5,5)
  assert np.array_equal(ims[0,0],ims[1,0]) and np.array_equal(ims[0,2],ims[1,2]) and np.array_equal(ac[0],ac[1])
  assert not np.array_equal(ims[0,1],ims[1,1]) and not np.array_equal(ims[0,3],ims[1,3])
  ids.append(pid);pix.append(ims);a.append(ac[0]);h.append(hashlib.sha256(ims[0,2].tobytes()).hexdigest())
 assert len(ids)==N
 return dict(ids=np.asarray(ids),rgb=np.stack(pix),actions=np.stack(a),query_hash=np.asarray(h),manifest=row)
def normalizer():
 x=json.loads((R/'cw_registry.json').read_text());z=next(i for i in x['components'] if i['component_id']==TASK)['development_evaluation']['action_normalization']
 p=json.loads((R/'preplay_action_scalers.json').read_text())['ogbcube']
 assert np.max(np.abs(np.array(z['mean'])-p['action_mean']))<1e-7 and np.max(np.abs(np.array(z['std'])-p['action_scale']))<1e-7
 return np.asarray(z['mean'],np.float32),np.asarray(z['std'],np.float32)
@torch.inference_mode()
def encode(m,d):
 # Non-recurrent author encoder can be applied to unique single frames exactly.
 flat=d['rgb'].reshape(-1,*d['rgb'].shape[-3:])
 # deduplicate identical frames only (no labels).
 hs=[hashlib.sha256(x.tobytes()).hexdigest() for x in flat];ix={};u=[];take=[]
 for i,h in enumerate(hs):
  if h not in ix:ix[h]=len(u);u.append(flat[i])
  take.append(ix[h])
 em=[];ss=[]
 for i in range(0,len(u),8):
  v=torch.from_numpy(np.stack(u[i:i+8])).permute(0,3,1,2).float()/255
  v=(v-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
  v=torch.nn.functional.interpolate(v,size=(192,192),mode='bilinear',align_corners=False,antialias=True)
  info=m.encode(dict(pixels=v[:,None]))
  em.append(info['emb'][:,0].numpy());ss.append(info['slots'][:,0].numpy())
 e=np.concatenate(em)[take].reshape(N,2,4,-1);s=np.concatenate(ss)[take].reshape(N,2,4,4,-1)
 mean,std=normalizer();a=((d['actions'][:,:3]-mean)/std).reshape(N,3,25);a=np.repeat(a[:,None],2,axis=1)
 print('encoded',d['manifest']['split'],len(u),e.shape,s.shape,flush=True)
 return e,s,a
@torch.inference_mode()
def pred(m,e,s,a,history='matched'):
 E=e.copy();S=s.copy()
 if history=='swapped':E[:,:,1]=E[:,::-1,1];S[:,:,1]=S[:,::-1,1]
 if history=='uninformative':E[:,:,1]=E[:,:,0];S[:,:,1]=S[:,:,0]
 z=[];p=[];g=[]
 for i in range(0,N,8):
  ef=torch.from_numpy(E[i:i+8,:,:3].reshape(-1,3,E.shape[-1]));sf=torch.from_numpy(S[i:i+8,:,:3].reshape(-1,3,4,S.shape[-1]))
  ac=torch.from_numpy(a[i:i+8].reshape(-1,3,25));ae=m.action_encoder(ac)
  sp=m.predict(sf,ae)[:,-1:]
  gp=m.predict_global(ef,ae)[:,-1]
  sr=m.readout(sp)[0][:,0]
  z.append(sp[:,0].numpy());p.append(sr.numpy());g.append(gp.numpy())
 P=np.concatenate(p).reshape(N,2,-1);G=np.concatenate(g).reshape(N,2,-1);Sout=np.concatenate(z).reshape(N,2,4,-1)
 # Only own observed history, query, command enter features.
 h=np.concatenate([E[:,:,1]-E[:,:,0],E[:,:,2]-E[:,:,1]],axis=-1)
 features=np.concatenate([E[:,:,2],h,a.reshape(N,2,-1)],axis=-1)
 return P,G,Sout,features
def met(p,t,c):
 err=np.square(p-t).reshape(N,2,-1).sum(-1);wrong=np.square(p-t[:,::-1]).reshape(N,2,-1).sum(-1);cross=np.square(p[:,::-1]-t).reshape(N,2,-1).sum(-1)
 d=(t[:,1]-t[:,0]).reshape(N,-1);dp=(p[:,1]-p[:,0]).reshape(N,-1);sep=np.any(d!=0,1)
 assert sep.all()
 return dict(accuracy=float((err<wrong).mean()),history_win=float((err<cross).mean()),nre=float(np.square(dp-d).sum()/np.square(d).sum()),endpoint_ratio=float(err.sum()/np.square(c-t).sum()),pairs=N,target_separated=int(sep.sum()))
def fit(tr,dv):
 x=tr['features'].reshape(N*2,-1).astype(float);xd=dv['features'].reshape(N*2,-1).astype(float)
 y=(tr['target']-tr['slot_readout']).reshape(N*2,-1).astype(float)
 mu=x.mean(0);sd=np.maximum(x.std(0),1e-3)
 x=(x-mu)/sd;xd=(xd-mu)/sd
 x=np.column_stack([x,np.ones(len(x))]);xd=np.column_stack([xd,np.ones(len(xd))])
 out={'mu':mu,'sd':sd};report={}
 for name in ['direct_residual','paired_residual']:
  best=None;logs=[]
  for reg in [.1,1.,10.,100.]:
   X=x;Y=y
   if name=='paired_residual':
    X=np.concatenate([x,x[::2]-x[1::2]]);Y=np.concatenate([y,y[::2]-y[1::2]])
   # Dual ridge (regularization also applied to intercept).
   coef=X.T@solve(X@X.T+reg*np.eye(len(X)),Y,assume_a='pos')
   p=dv['slot_readout']+(xd@coef).reshape(dv['target'].shape)
   m=met(p,dv['target'],dv['current']);score=m['nre']+m['endpoint_ratio'];logs.append(dict(m,reg=reg))
   if best is None or score<best[0]:best=(score,coef,reg,m)
  out[name+'_coef']=best[1];out[name+'_reg']=np.array(best[2]);report[name]=dict(best[3],reg=best[2],grid=logs)
 return out,report
def evaluate(m,split):
 d=data(split);e,s,a=encode(m,d);p,g,sp,x=pred(m,e,s,a);ps,gs,sps,xs=pred(m,e,s,a,'swapped');pn,gn,spn,xn=pred(m,e,s,a,'uninformative')
 return dict(ids=d['ids'],query_hash=d['query_hash'],example=d['rgb'][0],target=e[:,:,3],current=e[:,:,2],slot_target=s[:,:,3],slot_current=s[:,:,2],slot_readout=p,global_pred=g,slot_pred=sp,features=x,slot_readout_swapped=ps,global_pred_swapped=gs,slot_pred_swapped=sps,features_swapped=xs,slot_readout_no_evidence=pn,global_pred_no_evidence=gn,features_no_evidence=xn)
def scores(d,f=None):
 res={}
 for k in ['slot_readout','global_pred','slot_readout_swapped','global_pred_swapped','slot_readout_no_evidence','global_pred_no_evidence']:
  res[k]=met(d[k],d['target'],d['current'])
 for k in ['slot_pred','slot_pred_swapped']:res[k]=met(d[k],d['slot_target'],d['slot_current'])
 predout={}
 if f is not None:
  for k in ['direct_residual','paired_residual']:
   for suffix in ['', '_swapped','_no_evidence']:
    x=d['features'+suffix].reshape(N*2,-1);x=(x-f['mu'])/f['sd'];x=np.column_stack([x,np.ones(len(x))])
    p=d['slot_readout'+suffix]+(x@f[k+'_coef']).reshape(d['target'].shape)
    predout[k+suffix]=p;res[k+suffix]=met(p,d['target'],d['current'])
 return res,predout
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['fit','test'],required=True);a=ap.parse_args();m=model();out=R/'results';out.mkdir(exist_ok=True)
 if a.stage=='fit':
  tr=evaluate(m,'training');dv=evaluate(m,'development');assert not set(tr['query_hash'])&set(dv['query_hash'])
  np.savez_compressed(out/'training.npz',**tr);np.savez_compressed(out/'development.npz',**dv)
  f,report=fit(tr,dv);np.savez_compressed(out/'residual_weights.npz',**f)
  (out/'freeze.sha256').write_text(digest(out/'residual_weights.npz'))
  (out/'development.json').write_text(json.dumps(dict(native=scores(dv)[0],selected=report),indent=2))
  print('fit frozen',report,flush=True)
 else:
  assert digest(out/'residual_weights.npz')==(out/'freeze.sha256').read_text()
  f=np.load(out/'residual_weights.npz');te=evaluate(m,'test')
  tr=np.load(out/'training.npz');dv=np.load(out/'development.npz')
  assert not set(te['query_hash'])&(set(tr['query_hash'])|set(dv['query_hash']))
  met,preds=scores(te,f);np.savez_compressed(out/'test.npz',**te,**preds)
  report={'pairs':N,'train_dev_test_query_hash_overlap':0,'test_pair_id_overlap':len(set(te['ids'])&(set(tr['ids'])|set(dv['ids']))),'metrics':met}
  (out/'test.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=='__main__':main()
