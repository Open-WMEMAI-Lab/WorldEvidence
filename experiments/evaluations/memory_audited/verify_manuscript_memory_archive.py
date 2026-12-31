"""Verify the full36 recurrence measurements from the original archive and the native runner's physical replay records."""
from pathlib import Path
from io import BytesIO
import argparse, hashlib, json, zipfile
import numpy as np
P = Path(__file__).resolve().parent
EXPECTED = '6d573d19a6e8b142dd7baa10f00ad82a97bea7962dd374ae59414b908395925d'
sha = lambda b: hashlib.sha256(b).hexdigest()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    assert sha(args.archive.read_bytes()) == EXPECTED
    receipt = json.loads((P/'receipt.json').read_text())
    assert receipt['completed_cases'] == list(range(14,50))
    assert receipt['complete_matched_arms'] == 864 and not receipt['pending_case_ids']
    assert receipt['native_control_steps'] == receipt['per_run_exact_replay_controls'] == 138240
    rows = {}
    traces = {}
    relative_steps = np.arange(-20,41)
    with zipfile.ZipFile(args.archive) as archive:
        assert archive.testzip() is None
        for row in receipt['rows']:
            key = (row['case'],row['schedule'],row['method'])
            assert key not in rows
            raw = archive.read(f'raw/{key[0]:02d}-{key[1]}-{key[2]}.npz')
            assert sha(raw) == row['sha256']
            with np.load(BytesIO(raw), allow_pickle=False) as d:
                q, a = d['path'], d['actions']
                assert q.shape == (161,4) and a.shape == (160,2)
                e = np.linalg.norm((q[:,:2]-d['goal']+np.pi)%(2*np.pi)-np.pi,axis=-1)
                switch = int(d['switches'][1])
                h = np.flatnonzero(e[switch+1:]<=.15)
                values = dict(terminal=e[-1],success=int(e[-1]<=.15),
                    sustained=int(np.max(e[-10:])<=.15),
                    recovery=int(h[0]+1) if len(h) else 160-switch+1,
                    recurrence_mean_error=float(e[switch+1:].mean()),
                    controller_action_effort=float(np.sum(a**2)),
                    damping_mae=float(np.abs(d['estimated_damping']-d['true_damping']).mean()))
                assert all(abs(float(v)-float(row[f]))<1e-12 for f,v in values.items()), key
                rows[key] = values
                if key[2] in ('nominal','recent','reset','recurrent'):
                    traces[key] = e[switch+relative_steps]
    assert len(rows) == 864 and len(traces) == 576
    boot = np.random.default_rng(20261226).integers(0,36,(4000,36))
    old = json.loads((P/'paired_summary.json').read_text())
    checked = 0
    for condition, result in old.items():
        for method, fields in result['means'].items():
            for field, target in fields.items():
                v = np.array([rows[(i,condition,method)][field] for i in range(14,50)])
                assert abs(v.mean()-target)<1e-12
                checked += 1
        for contrast, fields in result['paired_contrasts'].items():
            a,b = contrast.split('_minus_')
            for field,target in fields.items():
                v=np.array([float(rows[(i,condition,a)][field])-float(rows[(i,condition,b)][field]) for i in range(14,50)])
                assert abs(v.mean()-target['mean'])<1e-12
                assert np.allclose(np.quantile(v[boot].mean(1),[.025,.975]),target['paired_ci95'],rtol=0,atol=1e-12)
                checked+=1
    temporal=json.loads((P/'TEMPORAL_RAW_AUDIT.json').read_text())
    assert checked == 280
    for condition, methods in temporal['summary'].items():
        for method,target in methods.items():
            v=np.stack([traces[(i,condition,method)] for i in range(14,50)])
            assert v.shape == (36,61)
            assert np.allclose(v.mean(0),target['mean'],rtol=0,atol=1e-12)
            assert np.allclose(np.quantile(v[boot].mean(1),[.025,.975],axis=0),target['pointwise95'],rtol=0,atol=1e-12)
    print('PASS: 864 raw arms; seven metrics each; 280 aggregate and paired records; 576 aligned raw-arm traces.')
if __name__=='__main__':
    main()
