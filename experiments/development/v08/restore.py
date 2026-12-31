"""Restore the frozen V7 fits and diagnostic probes."""
import argparse,json,os,hashlib,zipfile
from pathlib import Path
from .branch_model_v8 import WEIGHTS,PROBES,verify_v7
ARCHIVE="e14ed3bf069460a0acef52c8a8cfc9d7732e9bc0020e0bea20f8a5040f0f9fe7"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def restore(root,dest):
    try:verify_v7(dest);return dest
    except (OSError,RuntimeError):pass
    seen=set()
    for directory,children,files in os.walk(root,followlinks=True):
        p=Path(directory);key=p.resolve()
        if key in seen:children.clear();continue
        seen.add(key)
        if "contract.json" in files:
            try:verify_v7(p);return p
            except (OSError,RuntimeError):pass
        for n in files:
            f=p/n
            try:
                if not f.is_file() or f.stat().st_size!=196053865 or sha(f)!=ARCHIVE:continue
            except OSError:continue
            dest.mkdir(parents=True,exist_ok=True)
            names=["contract.json",*(n+"/best.pt" for n in WEIGHTS),*("evaluation/"+n+"-probe.npz" for n in PROBES)]
            with zipfile.ZipFile(f) as z:
                for name in names:
                    target=dest/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
            verify_v7(dest);return dest
    raise RuntimeError("Original completed worldevidence-visual-v7.zip (not checkpoint-only archive) not mounted. Attach it as Kaggle input.")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--input",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    print(restore(a.input,a.out))
if __name__=="__main__":main()
