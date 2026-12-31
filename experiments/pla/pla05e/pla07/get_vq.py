from pathlib import Path
from huggingface_hub import hf_hub_download
import hashlib,shutil
P=Path(__file__).resolve().parent.parent/'pla06/vqbet';P.mkdir(parents=True,exist_ok=True)
repo='lerobot/vqbet_pusht';rev='7ce0176df21f24097fec4f1d3ffbb95573eaffc3'
name='model.safetensors';expected='2b1f2e478621f91a00c36cfa0dc06bf8f5ab1cc7d1bc1d86f58e53fec33b866b'
f=P/name
if not f.exists():
 src=Path(hf_hub_download(repo,filename=name,revision=rev))
 assert hashlib.file_digest(src.open('rb'),'sha256').hexdigest()==expected
 shutil.copyfile(src,f)
assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==expected
print('VQ checkpoint verified')
