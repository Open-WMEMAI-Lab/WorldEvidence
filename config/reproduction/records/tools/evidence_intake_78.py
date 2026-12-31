"""Verify archive identities during intake."""
import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

REQUIRED = {
    "v12": ("checkpoint","figures","independent-audit","lift-data","negative-controls","push-data","results"),
    "v13": ("source","fitted","checkpoint","results","media"),
    "v14": ("checkpoint","results"),
    "v15": ("features","results"),
}
AUDITS = {
    "v12": ("independent-audit","audit.json","v12_saved_predictions_replayed"),
    "v13": ("results","audit.json","sequential_simulator_trace_audit"),
    "v14": ("results","audit.json","v14_matched_history_trace_audit"),
    "v15": ("results","results/audit.json","v15_saved_coefficients_replayed"),
}
ERRORS = (RuntimeError,OSError,ValueError,KeyError,TypeError,EOFError,NotImplementedError,zipfile.BadZipFile)


def require(ok,msg):
    if not ok:raise RuntimeError(msg)


def scan(roots):
    files=set()
    seen=set()
    for root in roots:
        if root.is_file():
            files.add(root)
            continue
        for folder,dirs,names in os.walk(root,followlinks=True):
            p=Path(folder);key=p.resolve()
            if key in seen:
                dirs.clear()
                continue
            seen.add(key)
            files.update(p/n for n in names if (p/n).is_file())
    return sorted(files)


class Source:
    def __init__(self,path,member=None,size=None):
        self.path,self.member=path,member
        self.size=path.stat().st_size if member is None else size
        self.name=path.name if member is None else PurePosixPath(member).name
        self.label=str(path) if member is None else str(path)+"::"+member

    @contextmanager
    def open(self):
        if self.member is None:
            with self.path.open("rb") as f:yield f
        else:
            with zipfile.ZipFile(self.path) as z:
                with z.open(self.member) as f:yield f

    def digest(self):
        h=hashlib.sha256()
        with self.open() as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
        return h.hexdigest()

    def json(self):
        require(self.size<1000000,"Oversized manifest: "+self.label)
        with self.open() as f:return json.load(f)

    @contextmanager
    def archive(self,scratch):
        if self.member is None:
            with zipfile.ZipFile(self.path) as z:yield z
        else:
            # Stream one original archive to scratch; no arbitrary member extraction.
            require(shutil.disk_usage(scratch).free>self.size,"Insufficient scratch space for "+self.label)
            with tempfile.TemporaryFile(dir=scratch) as tmp:
                with self.open() as f:shutil.copyfileobj(f,tmp,1024*1024)
                require(tmp.tell()==self.size,"Nested archive size changed")
                tmp.seek(0)
                with zipfile.ZipFile(tmp) as z:yield z


def sources(roots):
    files=scan(roots)
    result=[Source(p) for p in files]
    warnings=[]
    for p in files:
        if p.suffix.lower() not in (".zip",".bin"):continue
        try:
            if not zipfile.is_zipfile(p):continue
            with zipfile.ZipFile(p) as z:
                # A combined bundle may have arbitrary parent directories and filename.
                members=[i for i in z.infolist() if not i.is_dir() and
                         re.match(r"worldevidence-v1[2-5]-",PurePosixPath(i.filename).name,re.I)
                         and PurePosixPath(i.filename).suffix.lower() in (".zip",".bin",".json")]
                if not members:continue
                require(len(z.namelist())==len(set(z.namelist())),"Duplicate outer ZIP members")
                result.extend(Source(p,i.filename,i.file_size) for i in members)
        except ERRORS as e:warnings.append(str(p)+": "+str(e))
    return result,warnings


def read_json(z,name):
    require(z.namelist().count(name)==1,"Missing or duplicate JSON member: "+name)
    data=json.loads(z.read(name))
    json.dumps(data,allow_nan=False)  # refuse nonfinite or malformed scientific JSON
    return data


def saved_summary(version,z):
    _,member,status=AUDITS[version]
    audit=read_json(z,member)
    require(audit["status"]==status,"Saved audit status mismatch")
    if version=="v12":
        return {k:audit[k] for k in ("jobs","prediction_rows","max_coordinate_delta_m","macro","contrasts","primary_descriptive_pass")}
    if version=="v13":
        require(len(audit["records"])==480,"V13 audit coverage mismatch")
        pair=read_json(z,"paired-outcomes.json")
        require(pair["source_sha"]==hashlib.sha256(z.read("audit.json")).hexdigest(),"V13 paired report source mismatch")
        return dict(episodes=len(audit["records"]),totals=audit["totals"],paired=pair["primary"],by_task=pair["by_task"])
    if version=="v14":
        require(audit["contexts"]==96 and audit["branches"]==768,"V14 audit coverage mismatch")
        return {k:audit[k] for k in ("contexts","branches","primary","groups")}
    summary={k:audit[k] for k in ("prediction_rows","contrasts","primary_descriptive_pass")}
    summary["forecast_metrics"]=read_json(z,"results/summary.json")
    return summary


def valid_manifest(data,prefix):
    require(isinstance(data,dict) and data,"Empty or invalid manifest")
    for name,m in data.items():
        require(re.fullmatch(re.escape(prefix)+r"[a-z0-9-]+\.zip",name),"Unexpected asset name: "+name)
        require(type(m["bytes"]) is int and m["bytes"]>0 and
                re.fullmatch(r"[0-9a-f]{64}",m["sha256"]),"Invalid identity: "+name)
    return data


def intake(roots,scratch=None):
    scratch=Path(scratch or tempfile.gettempdir())
    scratch.mkdir(parents=True,exist_ok=True)
    entries,warnings=sources(roots)
    by_size={}
    for s in entries:by_size.setdefault(s.size,[]).append(s)
    hashes={};crc=set()
    report=dict(status="archive_intake_only",versions={},scan_warnings=warnings,
                roots=[str(p) for p in roots],files_seen=len(entries),
                limits="SHA-256 and ZIP CRC against supplied manifests. Saved summaries are not independent numerical replay. Missing originals are not recreated.")
    for version,parts in REQUIRED.items():
        prefix="worldevidence-"+version+"-"
        expected={prefix+k+".zip" for k in parts}
        v=dict(status="intake_incomplete",assets={},missing=[],errors=[],summary=None,manifest_sources=[])
        report["versions"][version]=v
        try:
            manifests=[s for s in entries if s.name.startswith(prefix+"manifest") and s.name.endswith(".json")]
            require(manifests,"Original manifest missing")
            data=valid_manifest(manifests[0].json(),prefix)
            require(all(valid_manifest(s.json(),prefix)==data for s in manifests),"Conflicting manifests")
            v["manifest_sources"]=[s.label for s in manifests]
        except ERRORS as e:
            v["errors"].append(str(e));v["missing"]=sorted(expected)
            print(version,"INCOMPLETE:",str(e),flush=True)
            continue
        v["expected"]=data
        v["missing"]=sorted(expected-set(data))
        if v["missing"]:v["errors"].append("Manifest omits required archives")
        for name,m in sorted(data.items()):
            found=None
            for s in by_size.get(m["bytes"],[]):
                try:
                    if s.label not in hashes:hashes[s.label]=s.digest()
                    if hashes[s.label]==m["sha256"]:
                        found=s;break
                except ERRORS as e:v["errors"].append("Unreadable candidate "+s.label+": "+str(e))
            if found is None:
                v["missing"].append(name)
                print("  Expected:",name,m["bytes"],"bytes",m["sha256"],flush=True)
                stem=name.removesuffix(".zip")
                candidates=[dict(path=s.label,bytes=s.size) for s in entries if s.name.startswith(stem)][:10]
                if candidates:v.setdefault("named_candidates",{})[name]=candidates
                continue
            try:
                with found.archive(scratch) as z:
                    if found.label not in crc:
                        require(len(z.namelist())==len(set(z.namelist())),"Duplicate ZIP members")
                        require(z.testzip() is None,"ZIP CRC failure")
                        crc.add(found.label)
                    v["assets"][name]=dict(path=found.label,**m)
                    if name==prefix+AUDITS[version][0]+".zip":
                        v["summary"]=saved_summary(version,z)
                    if version=="v12" and name==prefix+"negative-controls.zip":
                        neg=read_json(z,"report.json")
                        require(neg["status"]=="negative_controls_complete","V12 negative controls incomplete")
                        v["negative_controls"]=neg
            except ERRORS as e:v["errors"].append(name+": "+str(e))
        if version=="v12" and v["summary"] is not None and "negative_controls" in v:
            v["summary"]["negative_controls"]=v["negative_controls"]
        v["missing"]=sorted(set(v["missing"]))
        v["archive_count_expected"]=len(set(data)|expected)
        v["archive_count_verified"]=len(v["assets"])
        v["all_archives_verified"]=not v["missing"] and set(data)==set(v["assets"])
        if v["all_archives_verified"] and v["summary"] is not None and not v["errors"]:
            v["status"]="archive_verified_saved_audit_read"
        print(version,v["status"],"archives",len(v["assets"]),"/",v["archive_count_expected"],flush=True)
        for n in v["missing"]:print("  MISSING:",n,flush=True)
        for e in v["errors"]:print("  ERROR:",e,flush=True)
    report["all_archives_verified"]=all(v.get("all_archives_verified",False) for v in report["versions"].values())
    report["complete"]=all(v["status"]=="archive_verified_saved_audit_read" for v in report["versions"].values())
    report["status"]="complete_saved_audit_intake" if report["complete"] else "partial_intake"
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scratch",type=Path,default=Path(tempfile.gettempdir()))
    p.add_argument("--strict",action="store_true",help="Exit nonzero if any required evidence is unavailable")
    a=p.parse_args()
    report=intake(a.root,a.scratch)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,a.out)
    print("Archive intake:",report["status"],flush=True)
    print("Report:",a.out,flush=True)
    if not report["complete"]:
        print("Evidence incomplete. Preserve originals; do not rerun earlier experiments or claim independent verification.",flush=True)
    return int(a.strict and not report["complete"])


if __name__=="__main__":
    raise SystemExit(main())
