"""Collect the completed upstream evaluation and its recorded videos."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import zipfile

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""): h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args(); results=a.work/"results"
    complete=json.loads((results/"complete.json").read_text())
    metric=results/"tworoom_results.txt"
    if complete["status"]!="official_pretrained_id_evaluation" or complete["result_sha"]!=sha(metric):
        raise RuntimeError("Original result not complete or hash mismatch")
    raw=metric.read_text()
    match=re.search(r"'episode_successes':\s*array\(\[(.*?)\]\)",raw,re.S)
    if not match: raise RuntimeError("Missing episode outcomes")
    success=[v=="True" for v in re.findall(r"\bTrue\b|\bFalse\b",match.group(1))]
    rate=re.search(r"'success_rate':\s*([\d.]+)",raw)
    if len(success)!=50 or rate is None or abs(float(rate.group(1))-100*sum(success)/50)>1e-8:
        raise RuntimeError("Episode outcomes disagree with aggregate")
    videos=sorted((a.work/"weights").glob("*.mp4"))
    records={f"results/{p.name}":sha(p) for p in results.iterdir() if p.is_file()}
    records.update({f"videos/{p.name}":sha(p) for p in videos})
    receipt=dict(episodes=len(success),successes=sum(success),success_rate=100*sum(success)/50,
                 video_count=len(videos),video_coverage_complete=len(videos)==50,files=records)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temp=a.out.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_STORED) as z:
        for name in records:
            d,n=name.split("/",1)
            z.write((results if d=="results" else a.work/"weights")/n,name)
        z.writestr("archive_receipt.json",json.dumps(receipt,indent=2))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None: raise RuntimeError("Archive CRC failure")
    temp.replace(a.out)
    print(json.dumps({k:v for k,v in receipt.items() if k!="files"},indent=2))
    print("Evidence:",a.out,"SHA256:",sha(a.out))
if __name__=="__main__": main()
