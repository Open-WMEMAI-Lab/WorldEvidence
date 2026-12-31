import urllib.request,json,hashlib
from pathlib import Path
repo='HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
r=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+repo,timeout=20))
rev=r['sha'];p=Path(__file__).resolve().parent/'smolvlm_arch';p.mkdir(exist_ok=True)
entries=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true',timeout=20))
(p/'provenance.json').write_text(json.dumps({'repo':repo,'rev':rev,'entries':entries},indent=2))
for e in entries:
 f=e['path']
 if e['type']=='file' and e['size']<30000000 and f.endswith(('.json','.jinja','.txt','.model')):
  dst=p/f;dst.parent.mkdir(parents=True,exist_ok=True)
  with urllib.request.urlopen(f'https://huggingface.co/{repo}/resolve/{rev}/{f}',timeout=60) as h:dst.write_bytes(h.read())
  assert dst.stat().st_size==e['size']
  if e.get('lfs'):assert hashlib.sha256(dst.read_bytes()).hexdigest()==e['lfs']['oid']
  print(f,e['size'],flush=True)
