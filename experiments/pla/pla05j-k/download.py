import concurrent.futures,json,hashlib,pathlib,subprocess
R=pathlib.Path(__file__).resolve().parents[1]/'pla05i'
rev='7333a70f44bbe96ed84ac8dfb565e65766cd2194'
m=[json.loads(x) for x in (R/'upstream/contextworld/resources/manifest.jsonl').read_text().splitlines()]
wanted=[]
for task in ['contact_friction','action_strength','motion_damping']:
 rows=sorted([q for q in m if q.get('component')==task and q.get('split')=='training' and '/data/' in q['path']],key=lambda q:q['path'])
 # First two training fragments, third independently selected confirmation fragment. The previously used first fragment is unchanged.
 for i in range(3):wanted.append(dict(rows[i],task=task,partition='fit' if i<2 else 'confirmation'))
def fetch(x):
 out=R/'data'/x['path'];out.parent.mkdir(parents=True,exist_ok=True)
 if out.exists() and out.stat().st_size==x['bytes'] and hashlib.sha256(out.read_bytes()).hexdigest()==x['sha256']:return dict(x,status='verified')
 url=f'https://huggingface.co/datasets/ag6666/ContextWorld/resolve/{rev}/'+x['path']
 for _ in range(2):
  p=subprocess.run(['curl','--http1.1','-fL','--connect-timeout','20','--max-time','360','--max-filesize',str(x['bytes']),'-o',str(out),url],capture_output=True)
  if p.returncode==0 and out.stat().st_size==x['bytes'] and hashlib.sha256(out.read_bytes()).hexdigest()==x['sha256']:print('verified',x['path'],flush=True);return dict(x,status='verified')
  out.unlink(missing_ok=True)
 return dict(x,status='failed')
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as p:r=list(p.map(fetch,wanted))
(pathlib.Path(__file__).resolve().parent/'results'/'source_fragments.json').write_text(json.dumps(r,indent=2))
print([(x['task'],x['partition'],x['status']) for x in r],flush=True)
