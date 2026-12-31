"""Package raw artifacts in reproducible checksum-indexed private bundles."""
import argparse,hashlib,json,zipfile
from pathlib import Path
def chunk(name,base,paths,dest,limit=55_000_000):
    parts=[];cur=[];size=0
    for f in sorted(paths):
        n=f.stat().st_size
        if cur and size+n>limit:parts.append(cur);cur=[];size=0
        cur.append(f);size+=n
    if cur:parts.append(cur)
    out=[]
    for i,fs in enumerate(parts,1):
        p=dest/f'{name}_{i:02d}.zip'
        with zipfile.ZipFile(p,'w',zipfile.ZIP_STORED) as z:
            for f in fs:z.write(f,f.relative_to(base))
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
        out.append({'name':p.name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'md5':hashlib.md5(p.read_bytes()).hexdigest(),'members':len(fs)})
        print(out[-1],flush=True)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['compound','settling','safety'],required=True);a=p.parse_args()
    root=Path(__file__).resolve().parent;dest=root/'archives';dest.mkdir(exist_ok=True)
    base=root/({'compound':'results','settling':'settling_results','safety':'safety_results'}[a.study])
    fs=list(base.rglob('*.npz'))+list(base.glob('*.json'))
    assert (base/'verification.json').exists()
    out=chunk(a.study,base,fs,dest);(dest/(a.study+'_local_manifest.json')).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
