"""Package source and every raw native episode in small, hash-pinned archives."""
import hashlib, json, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
run=ROOT/'run';export=ROOT/'exports';export.mkdir(exist_ok=True)
v=json.loads((run/'verification.json').read_text())
assert v['episodes']==360 and v['exact_trajectory_and_metric_checks']
source=['PROTOCOL.json','POSTERIOR_PROTOCOL.json','beam.c','run_depth.py','posterior_cue.py','verify_depth.py','make_table.py','SOURCE_SHA256SUMS','FINAL_SOURCE_SHA256SUMS','POSTERIOR_SOURCE_SHA256SUMS','package_depth.py','run.log','posterior.log','verify.log']
meta=['run/neural_weights.npz','run/training_receipt.json','run/posterior_scales.npy','run/posterior_calibration.json','run/results.json','run/posterior_results.json','run/verification.json','run/table_depth.tex']
cohorts=['ID','cue_shift','parameter_ood','tether_ood','compound_ood']
records=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(name,paths):
    zpath=export/name
    entries=[]
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for path in paths:
            path=Path(path);rel=str(path.relative_to(ROOT));z.write(path,rel);entries.append({'path':rel,'bytes':path.stat().st_size,'sha256':sha(path)})
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        for e in entries:assert hashlib.sha256(z.read(e['path'])).hexdigest()==e['sha256']
    assert zpath.stat().st_size<85*1024**2
    records.append({'name':name,'bytes':zpath.stat().st_size,'sha256':sha(zpath),'md5':hashlib.md5(zpath.read_bytes()).hexdigest(),'members':len(entries),'entries':entries})
pack('WorldEvidence_PLA05A_Depth_Source.zip',[ROOT/x for x in source+meta])
for c in cohorts:
    paths=sorted((run/'episodes'/c).glob('*/*.npz'));assert len(paths)==72,(c,len(paths))
    pack(f'WorldEvidence_PLA05A_Depth_{c}.zip',paths)
manifest={'study':'Independent PLA05A planning-depth and cue association controls','episodes':360,'source_model_training_rows':9600,'source_model_development_rows':2400,'records':records,'parent_required':['physics.py','native.py','fast_macro.c','replicate.py','verify.py','protocol.json','run/train.npz','run/development.npz','run/weights.npz']}
(export/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
for r in records:print(r['name'],r['bytes'],r['sha256'],r['members'])
