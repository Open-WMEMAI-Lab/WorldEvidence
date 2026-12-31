from pathlib import Path
import urllib.request, json, hashlib, concurrent.futures, os
root=Path(__file__).resolve().parent
models={'smolvla':('cl047/MySmolvlaModel','7ab86422a76c4a4df6f13210cee801e75c64bfdf')}
def get(item):
 name,(repo,rev)=item; p=root/name;p.mkdir(exist_ok=True)
 meta=json.load(urllib.request.urlopen('https://huggingface.co/api/models/'+repo+'/tree/'+rev,timeout=30))
 (p/'repo_metadata.json').write_text(json.dumps(meta,indent=2))
 for v in sorted(meta,key=lambda v:v['size']):
  f=v['path']
  if f.endswith(('.json','.safetensors','.md')) and v['type']=='file':
   dst=p/f
   if not dst.exists():
    print('download',name,f,v['size'],flush=True)
    with urllib.request.urlopen('https://huggingface.co/'+repo+'/resolve/'+rev+'/'+f,timeout=120) as r, (p/(f+'.part')).open('wb') as w:
     while b:=r.read(1024*1024):w.write(b)
    os.replace(p/(f+'.part'),dst)
   assert dst.stat().st_size==v['size'],f
   if v.get('lfs'):
    assert hashlib.file_digest(dst.open('rb'),'sha256').hexdigest()==v['lfs']['oid'],f
 print('verified',name,rev,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(get,models.items()))
