import hashlib,json,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent;run=root/'run';export=root/'exports';export.mkdir(exist_ok=True)
v=json.loads((run/'verification.json').read_text());assert v['episodes']==240 and v['exact_trajectory_and_metric_checks']
records=[]
def pack(name,paths):
    out=export/name;entries=[]
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths:
            b=p.read_bytes();n=str(p.relative_to(root));z.writestr(n,b);entries.append({'path':n,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        for e in entries:assert hashlib.sha256(z.read(e['path'])).hexdigest()==e['sha256']
    b=out.read_bytes();assert len(b)<85*1024**2
    records.append({'name':name,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest(),'md5':hashlib.md5(b).hexdigest(),'members':len(entries),'entries':entries})
pack('WorldEvidence_PLA05A_ExtraControls_Source.zip',[root/x for x in ('PROTOCOL.json','PROTOCOL_NOTE.md','SOURCE_SHA256SUMS','run_extra.py','verify_extra.py','package_extra.py','run.log','verify.log','run/results.json','run/verification.json')])
for c in ('ID','cue_shift','parameter_ood','tether_ood','compound_ood'):
    paths=sorted((run/'episodes'/c).glob('*/*.npz'));assert len(paths)==48
    pack(f'WorldEvidence_PLA05A_ExtraControls_{c}.zip',paths)
m={'study':'Independent additional PLA05A control families','episodes':240,'records':records,'parent_required':['physics.py','native.py','fast_macro.c','replicate.py','verify.py','protocol.json','run/weights.npz','run/episodes']}
(export/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
for r in records:print(r['name'],r['bytes'],r['sha256'],r['members'])
