"""Recover exact public source parquet shards, pinned by revision and SHA256."""
from pathlib import Path
import json,hashlib,urllib.request
ROOT=Path(__file__).parent
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for folder in ['robot_records','bridge_audit']:
 d=ROOT/folder;p=json.loads((d/'protocol.json').read_text());repo=p.get('dataset') or p['source'];rev=p.get('revision') or p['rev']
 dest=d/'source';dest.mkdir(exist_ok=True)
 for name,h in (p.get('source_files') or p['sources']).items():
  f=dest/name
  if f.exists():
   assert digest(f)==h,(f,'digest mismatch; do not overwrite')
   continue
  url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/data/chunk-000/{name}'
  tmp=f.with_suffix('.part')
  with urllib.request.urlopen(url,timeout=120) as src,tmp.open('wb') as out:
   while (buf:=src.read(1024*1024)):out.write(buf)
  assert digest(tmp)==h,(name,'digest mismatch')
  tmp.replace(f);print('VERIFIED',f,h,flush=True)
