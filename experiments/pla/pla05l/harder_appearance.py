"""Stress-test frozen augmentation and duplication weights on the fifth Cube source fragment with photometric sensor shifts."""
import run as r, numpy as np, json, subprocess, hashlib
from pathlib import Path
from lance.file import LanceFileReader
R=r.R;task='cube_gripper_carry';root=R/'results'/task/'brightness_confirmation';out=R/'results'/task/'harder_appearance'
out.mkdir(parents=True,exist_ok=True)
# Declare stressors before fetching fifth fragment. No adjustment after scoring.
tests={'clean': [1.,1.,1.], 'attenuation_0.4':[.4,.4,.4], 'attenuation_0.25':[.25,.25,.25], 'color_gain':[.8,.55,.75]}
protocol={'fragment_index_zero_based':4,'interventions_on_middle_frame':tests,'frozen_weight_hash':(root/'freeze.sha256').read_text(),'scope':'photometric-only stress on genuine source records, not physical OOD'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
assert r.digest_file(root/'weights.npz')==protocol['frozen_weight_hash']
rows=sorted([x for x in r.MAN if x.get('component')==task and x.get('split')=='training' and '/data/' in x['path']],key=lambda x:x['path'])
row=rows[4];p=r.BASE/'data'/row['path']
if not p.exists():
 p.parent.mkdir(parents=True,exist_ok=True)
 subprocess.check_call(['curl','--http1.1','-fL','--retry','1','--max-time','180','--max-filesize',str(row['bytes']),'-o',str(p),f'https://huggingface.co/datasets/ag6666/ContextWorld/resolve/{r.REV}/'+row['path']])
rec=r.verified(p);f=np.load(root/'weights.npz');seen=np.load(root/'fit_hashes.npz');test=np.load(R/'results'/task/'test_predictions.npz');confirm=np.load(root/'predictions.npz')
prev_hash=set(seen['train_hash'])|set(seen['dev_hash'])|set(test['hashes'])|set(confirm['query_hash']);prev_ids=set(seen['train_ids'])|set(seen['dev_ids'])|set(test['ids'])|set(confirm['ids'])
# One read of underlying table shared by all stress tests.
tab=LanceFileReader(str(p)).read_all().to_table();metrics={};preds={}
for label,mult in tests.items():
 def encode(im,task):
  return r.descriptor(im,task),r.descriptor(np.clip(np.round(im.astype(float)*np.array(mult)[None,None,:]),0,255).astype(np.uint8),task)
 r.encode=encode
 data=r.decode(tab,task,'fresh fifth fragment '+label)
 assert not set(data['ids'])&prev_ids and not set(data['hashes'])&prev_hash
 q,h,_,c,t=r.features(data,'dark_history');x=np.column_stack([r.scale(q,f['muq'],f['sdq']),r.scale(h,f['muh'],f['sdh'])])
 for m in ('duplicate_clean','augment_dark'):
  pred=c+(r.kernel(x,f[m+'_x'],float(f['width']))@f[m+'_coef']).reshape(c.shape)
  name=m+'__'+label;preds[name]=pred;metrics[name]=r.metrics(data['ids'],pred,t,c,verify=True)
np.savez_compressed(out/'predictions.npz',ids=data['ids'],query_hash=data['hashes'],current=c,target=t,**preds)
def decisions(x,b):
 return np.stack([np.square(x[:,0]-b[:,0]).mean(-1)<np.square(x[:,0]-b[:,1]).mean(-1),np.square(x[:,1]-b[:,1]).mean(-1)<np.square(x[:,1]-b[:,0]).mean(-1)],axis=1).mean(1)
idx=np.random.default_rng(2026122525).integers(0,len(t),(10000,len(t)));delta={}
for label in tests:
 d=decisions(preds['augment_dark__'+label],t)-decisions(preds['duplicate_clean__'+label],t)
 delta[label]={'accuracy_change_pp':float(d.mean()*100),'paired_ci95_pp':(np.quantile(d[idx].mean(1),[.025,.975])*100).tolist()}
result={'source':rec,'pairs':len(data['ids']),'zero_exact_hash_or_id_overlap':True,'protocol':protocol,'metrics':metrics,'paired':delta}
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
