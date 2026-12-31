import hashlib,json,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent;out=root/'shield_run';exports=root/'exports'
assert json.loads((out/'verification.json').read_text())['episodes']==48
source=[root/x for x in ('SHIELD_PROTOCOL.json','SHIELD_SOURCE_SHA256SUMS','shield_cue.py','verify_shield.py','package_shield.py','shield.log','verify_shield.log')]
paths=source+list(sorted(out.glob('*.json')))+[out/'allowances.npy']+list(sorted((out/'episodes').glob('*/*/*.npz')))
zpath=exports/'WorldEvidence_PLA05A_Shield_Independent.zip'
entries=[]
with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in paths:
        data=p.read_bytes();name=str(p.relative_to(root));z.writestr(name,data);entries.append({'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
with zipfile.ZipFile(zpath) as z:
    assert z.testzip() is None
    for e in entries:assert hashlib.sha256(z.read(e['path'])).hexdigest()==e['sha256']
data=zpath.read_bytes();assert len(data)<85*1024**2
m={'name':zpath.name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'md5':hashlib.md5(data).hexdigest(),'members':len(entries),'entries':entries}
(exports/'manifest_shield.json').write_text(json.dumps(m,indent=2)+'\n');print(m['name'],m['bytes'],m['sha256'],m['members'])
