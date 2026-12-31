import pathlib,hashlib,json,subprocess
R=pathlib.Path(__file__).resolve().parent
def fetch(path,url,digest=None,blob=None,size=None):
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():subprocess.check_call(['curl','-fLsS','--retry','1','--max-time','300',url,'-o',str(path)])
 b=path.read_bytes()
 if size is not None:assert len(b)==size
 if digest is not None:assert hashlib.sha256(b).hexdigest()==digest
 if blob is not None:assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==blob
 print(path.name,hashlib.sha256(b).hexdigest())
for row in json.loads((R/'hf_tree.json').read_text()):
 p=R/'checkpoint'/row['path'].split('/')[-1];u='https://huggingface.co/JunkyByte/GOLeWM/resolve/a01541ef5604f5be0556362cf1bfe0f14cb57432/'+row['path']
 fetch(p,u,digest=row.get('lfs',{}).get('oid'),blob=None if 'lfs' in row else row['oid'],size=row['size'])
for row in json.loads((R/'cw_selected_manifest.json').read_text()):
 fetch(R/'data'/row['path'],'https://huggingface.co/datasets/ag6666/ContextWorld/resolve/7333a70f44bbe96ed84ac8dfb565e65766cd2194/'+row['path'],digest=row['sha256'],size=row['bytes'])
