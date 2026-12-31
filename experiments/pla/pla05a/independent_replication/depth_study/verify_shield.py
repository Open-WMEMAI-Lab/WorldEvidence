"""Independent exact replay and matched reset audit for the fresh shield comparison."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from verify import verify
from shield_cue import summarize,COHORTS,ARMS,get_seeds
out=HERE/'shield_run'
paths=sorted((out/'episodes').glob('*/*/*.npz'));assert len(paths)==48
with ProcessPoolExecutor(max_workers=3) as ex:rows=list(ex.map(verify,paths,chunksize=2))
old=json.loads((out/'results.json').read_text());assert old==summarize(out)
for c in COHORTS:
    seeds=get_seeds(c)
    for s in seeds:
        with np.load(out/'episodes'/c/'posterior'/f'{s}.npz') as a,np.load(out/'episodes'/c/'shield'/f'{s}.npz') as b:
            for k in ('initial','params','order','goals','length','pause','domain'):np.testing.assert_array_equal(a[k],b[k])
result={'episodes':48,'macros':sum(x['macros'] for x in rows),'microsteps':sum(x['microsteps'] for x in rows),'python_macro_checks':sum(x['python_macro_checks'] for x in rows),'exact_trajectory_and_metric_checks':True,'matched_reset_pairs':24,'results_sha256':hashlib.sha256((out/'results.json').read_bytes()).hexdigest()}
(out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
