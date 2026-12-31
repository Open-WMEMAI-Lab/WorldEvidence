"""Restore original V10 output bytes from one opaque package or five chunks."""
import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def recover(roots,out,package,expected):
    out.mkdir(parents=True,exist_ok=True)
    key=lambda q:(q["bytes"],q["sha256"])
    wanted={key(package),*(key(q) for q in package["parts"])}
    sizes={k[0] for k in wanted};found={};seen=set()
    for root in [out,*roots]:
        for directory,dirs,files in os.walk(root,followlinks=True):
            p=Path(directory).resolve()
            if p in seen:dirs.clear();continue
            seen.add(p)
            for n in files:
                f=Path(directory)/n
                if f.stat().st_size in sizes:
                    k=(f.stat().st_size,sha(f))
                    if k in wanted:found.setdefault(k,f)
    archive=found.get(key(package))
    if archive is None:
        missing=[q["name"] for q in package["parts"] if key(q) not in found]
        if missing:
            print(json.dumps({"status":"package_unavailable","missing_parts":missing},indent=2))
            return
        archive=out/package["package"]
        tmp=archive.with_suffix(".part")
        with tmp.open("wb") as dst:
            for q in package["parts"]:
                with found[key(q)].open("rb") as src:shutil.copyfileobj(src,dst,4*1024**2)
        if (tmp.stat().st_size,sha(tmp))!=key(package):
            tmp.unlink();raise RuntimeError("Reassembled package identity mismatch")
        os.replace(tmp,archive)
    byhash={}
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or any(n not in expected or Path(n).name!=n for n in names):
            raise RuntimeError("Unexpected transfer package members")
        if z.testzip() is not None:raise RuntimeError("Transfer CRC failure")
        for n in names:
            target=out/n;tmp=target.with_name(n+".part")
            with z.open(n) as src,tmp.open("wb") as dst:shutil.copyfileobj(src,dst,4*1024**2)
            if (tmp.stat().st_size,sha(tmp))!=key(expected[n]):
                tmp.unlink();raise RuntimeError("Original member identity mismatch: "+n)
            os.replace(tmp,target);byhash[key(expected[n])]=target
    for n,v in expected.items():
        src=byhash[key(v)];target=out/n
        if src!=target:
            tmp=target.with_name(n+".part");shutil.copyfile(src,tmp);os.replace(tmp,target)
        if (target.stat().st_size,sha(target))!=key(v):raise RuntimeError("Restored identity mismatch: "+n)
    receipt={"status":"original_v10_outputs_restored","verified":sorted(expected)}
    (out/"v10-transfer-receipt.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,action="append",required=True)
    for n in ("out","package","expected"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();recover(a.root,a.out,json.loads(a.package.read_text()),json.loads(a.expected.read_text()))
