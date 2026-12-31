"""Assemble source/results and raw simulator trajectories into bounded archives."""
from pathlib import Path
import json, zipfile, hashlib
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'run'
OUTPUT=ROOT/'release'
def sha(p,algorithm='sha256'):
    with p.open('rb') as f:return hashlib.file_digest(f,algorithm).hexdigest()
def main():
    (OUTPUT).mkdir(parents=True,exist_ok=True)
    verification=json.loads((RUN/'verification.json').read_text())
    assert verification['episode_replays']==384
    groups={
        'source_results': [p for p in ROOT.iterdir() if p.is_file() and (p.suffix in ('.py','.json','.c','.md') or p.name=='SOURCE_SHA256SUMS')]+[p for p in RUN.iterdir() if p.is_file()],
        'scaling_id':sorted((RUN/'episodes/scaling/ID').rglob('*.npz')),
        'scaling_tether':sorted((RUN/'episodes/scaling/tether_ood').rglob('*.npz')),
        'scaling_compound':sorted((RUN/'episodes/scaling/compound_ood').rglob('*.npz')),
        'guard':sorted((RUN/'episodes/guard').rglob('*.npz'))
    }
    assert [len(groups[k]) for k in ('scaling_id','scaling_tether','scaling_compound','guard')]==[96]*4
    receipt={}
    for key,files in groups.items():
        name=f'WorldEvidence_PLA05A_ScalingGuard_{key}.zip';path=OUTPUT/name
        with zipfile.ZipFile(path,'w') as z:
            for p in files:z.write(p,p.relative_to(ROOT),compress_type=zipfile.ZIP_STORED if p.suffix=='.npz' else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as z:assert z.testzip() is None and len(z.namelist())==len(files)
        receipt[key]={'file':name,'members':len(files),'bytes':path.stat().st_size,'sha256':sha(path),'md5':sha(path,'md5')}
        assert path.stat().st_size<100*1024*1024
    (OUTPUT/'archive_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
