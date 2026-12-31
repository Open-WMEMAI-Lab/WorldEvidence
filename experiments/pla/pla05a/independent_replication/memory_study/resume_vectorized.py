"""Provenance-preserving vectorization of the frozen probe evaluator."""
import json,hashlib,zipfile,time
from pathlib import Path
import numpy as np
from memory_study import evaluate,ROOT,COHORTS
def main():
    root=ROOT/'runs';prior=[p for c in COHORTS for p in sorted((root/c).glob('*.npz')) if not p.name.endswith('.tmp.npz')]
    archive=ROOT/'scalar_initial_results.zip'
    manifests=[]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_STORED) as z:
        for p in prior:z.write(p,p.relative_to(root))
        z.write(ROOT/'memory_study_scalar.py','memory_study_scalar.py')
        z.write(ROOT/'scalar_run.log','scalar_run.log')
    for p in prior:
        with np.load(p) as z:data={k:z[k] for k in z.files}
        out=evaluate(data)
        max_probe=float(np.nanmax(np.abs(out['probe_pred']-data['probe_pred'])))
        for key,v in out.items():
            if np.issubdtype(v.dtype,np.floating):np.testing.assert_allclose(v,data[key],rtol=1e-11,atol=1e-11,equal_nan=True)
            else:np.testing.assert_array_equal(v,data[key])
        before=hashlib.sha256(p.read_bytes()).hexdigest()
        data.update(out)
        tmp=p.with_suffix('.vector.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(p)
        manifests.append(dict(path=str(p.relative_to(root)),scalar_sha256=before,vectorized_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),probe_max_abs_delta=max_probe))
        print(str(p.relative_to(root)),max_probe,flush=True)
    (root/'vectorization_audit.json').write_text(json.dumps(dict(contexts=len(prior),max_probe_absolute_delta=max(x['probe_max_abs_delta'] for x in manifests),agreement_rtol=1e-11,agreement_atol=1e-11,scalar_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),comparisons=manifests),indent=2)+'\n')
if __name__=='__main__':main()
