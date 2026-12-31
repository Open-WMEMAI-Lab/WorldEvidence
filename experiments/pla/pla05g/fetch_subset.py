import collections, hashlib, importlib.util, json, math, pathlib, random, subprocess, tarfile, concurrent.futures, time
ROOT=pathlib.Path(__file__).resolve().parent
S=ROOT/'source'
spec=importlib.util.spec_from_file_location('cf', S/'dataset.py'); cf=importlib.util.module_from_spec(spec);spec.loader.exec_module(cf)
ds=cf.Dataset(S)
p=json.loads((ROOT/'protocol.json').read_text()); rng=random.Random(p['cohort_seed'])
groups=collections.defaultdict(list)
for r in ds.samples: groups[r['context_id']].append(r)
chosen=[]
for t in range(10):
 ids=[i for i,g in groups.items() if len(g)>=p['branches_per_context'] and ds.contexts[i]['task_id']==t]
 rng.shuffle(ids); parents=set()
 for i in ids:
  parent=ds.contexts[i]['parent_id']
  if parent in parents: continue
  parents.add(parent); chosen.append({'context':ds.contexts[i],'samples':rng.sample(groups[i],p['branches_per_context'])})
  if len(parents)==p['contexts_per_task']: break
assert len(chosen)==30
(ROOT/'selection.json').write_text(json.dumps(chosen,indent=2))
offsets={}; cur={}
for row in ds.samples+ds.contexts:
 shard=row['shard']; pos=cur.get(shard,0); offsets[row['path']]=pos
 cur[shard]=pos+512+math.ceil(row['bytes']/512)*512
for row in ds.shards:
 assert cur[row['path']] <= row['bytes'] and row['bytes']-cur[row['path']]<=11264
base='https://huggingface.co/datasets/OpenWAM-Stanford/LIBERO-CF64k/resolve/'+p['dataset_revision']+'/'
def fetch(row):
 pos=offsets[row['path']]; end=pos+511+row['bytes']; out=ROOT/'data'/row['path'];out.parent.mkdir(exist_ok=True,parents=True)
 for attempt in range(3):
  try:
   if out.exists(): data=out.read_bytes()
   else:
    # A unique URL parameter avoids accidental proxy cache reuse of signed byte ranges.
    url=base+row['shard']+'?download=true&member='+row['path'].split('/')[-1]
    proc=subprocess.run(['curl','-fsSL','--retry','1','--max-time','90','--max-filesize',str(512+row['bytes']),'--range',f'{pos}-{end}',url],capture_output=True,check=True)
    raw=proc.stdout
    assert len(raw)==512+row['bytes'],(len(raw),row['bytes'])
    header=tarfile.TarInfo.frombuf(raw[:512],'utf-8','strict')
    assert header.name==row['path'] and header.size==row['bytes'] and header.isfile(),(header.name,row['path'])
    data=raw[512:]
   assert hashlib.sha256(data).hexdigest()==row['sha256']
   detail=cf.validate_npz(data,context='sample_id' not in row)
   out.write_bytes(data)
   return {'path':row['path'],'sha256':row['sha256'],'range':[pos,end],**detail,'status':'verified'}
  except Exception as e:
   print(row['path'], 'attempt',attempt, type(e).__name__,str(e)[:200],flush=True); time.sleep(1)
 return {'path':row['path'],'status':'failed'}
rows=[r for c in chosen for r in [c['context'],*c['samples']]]
res=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
 for r in pool.map(fetch,rows):
  res.append(r); print(len(res),r['path'],r['status'],flush=True)
  (ROOT/'results/download_receipt.json').write_text(json.dumps(res,indent=2))
if all(r['status']=='verified' for r in res):
 by={r['path']:r for r in res}
 for group in chosen:
  assert len({by[r['path']]['boundary_sha256'] for r in group['samples']})==1
 print('ALL VERIFIED, shared boundaries',len(chosen))
else: raise SystemExit('Incomplete source subset')
