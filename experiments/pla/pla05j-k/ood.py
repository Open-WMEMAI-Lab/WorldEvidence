import pathlib,json,numpy as np,hashlib
import context_model as cm
R=pathlib.Path(__file__).resolve().parent;od=R/'results'/'ood';od.mkdir(exist_ok=True)
tasks=cm.TASKS;main_src=cm.src.copy();fresh_src=[dict(x,partition='confirmation') for x in json.loads((R/'results/fresh_source_fragments.json').read_text())]
# Materialize compact task-level inputs once. Target examples appear only in eval arrays.
cache={}
for t in tasks:
 cm.src=main_src
 cache[t]={'fit':cm.read(t,'fit'),'development':cm.read(t,'development')}
 cm.src=fresh_src;cache[t]['target']=cm.read(t,'confirmation')
 print('cached',t,flush=True)
report={}
for target in tasks:
 sources=[t for t in tasks if t!=target];tr=tuple(np.concatenate([cache[t]['fit'][i] for t in sources]) for i in range(4));dev=tuple(np.concatenate([cache[t]['development'][i] for t in sources]) for i in range(4))
 assert len(set(tr[0]))==len(tr[0]) and len(set(dev[0]))==len(dev[0])
 f,mod,grid=cm.fit(tr,dev)
 chosen=min(mod,key=lambda k:mod[k][0]);pdir=od/target;pdir.mkdir(exist_ok=True);np.savez_compressed(pdir/'weights.npz',**f);hh=hashlib.sha256((pdir/'weights.npz').read_bytes()).hexdigest()
 (pdir/'freeze.json').write_text(json.dumps({'sources':sources,'excluded_target':target,'selected':chosen,'weights_sha256':hh,'source_dev':{k:v[4] for k,v in mod.items()}},indent=2))
 # Access target only after freeze. Cache creation above only decoded publisher RGB into deterministic fixed features.
 d=cache[target]['target'];q,h,y,c,t=cm.feature(d);q=cm.standard(q,f['muq'],f['sdq']);h=cm.standard(h,f['muh'],f['sdh']);full=np.column_stack([q,h]);pr={'persistence':c.copy()}
 for name in ['history_kernel','paired_kernel']:
  width=float(f[name+'_w']);K=cm.kernel(full,f['full'],width)
  pred=K@f[name+'__coef'] if name=='history_kernel' else cm.kernel(q,f['qc'],width)@f[name+'__center']+K@f[name+'__response']
  pr[name]=c+pred.reshape(c.shape)
 report[target]={'source_tasks':sources,'source_train_pairs':len(tr[0]),'source_dev_pairs':len(dev[0]),'target_pairs':len(d[0]),'selected':chosen,'metrics':{k:cm.metric(d,p) for k,p in pr.items()}}
 np.savez_compressed(pdir/'predictions.npz',ids=d[0],hashes=d[3],current=c,target=t,**pr)
 print(target,report[target],flush=True)
(od/'summary.json').write_text(json.dumps(report,indent=2))
