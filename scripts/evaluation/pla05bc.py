#!/usr/bin/env python3
"""Reproduce missing PLA05B/C traces in a new output directory using the original archive, physical settings, weights, seeds and outcome criteria."""
import argparse, hashlib, json, os, pathlib, shutil, subprocess, sys, zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED = {'b': '86a9addd7614dd097f28e3dfb9e66df5eea5caa0019effc404567fb9ceea5654',
            'c': '8a82a802a1229551ac9aeb46241a21310bae0954db14164acb0523a199a9adcf'}
def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
READER_VARIANTS = {'b': ['86534fc0444ad06311afd64c03f1269c0c104856701ae224da14d6f906aadc02'], 'c': []}

def verify_core_archive(stage, path):
    value = sha(path)
    if value not in {EXPECTED[stage], *READER_VARIANTS[stage]}:
        raise ValueError("Core archive SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            parts = pathlib.PurePosixPath(member)
            if parts.is_absolute() or '..' in parts.parts:
                raise ValueError("Invalid archive member path")
        if archive.testzip() is not None:
            raise ValueError("Corrupt ZIP member")
    return value

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['b','c'])
    parser.add_argument('archive',type=pathlib.Path)
    parser.add_argument('--output',type=pathlib.Path,required=True)
    parser.add_argument('--workspace',type=pathlib.Path,default=ROOT)
    options=parser.parse_args(); stage=options.stage
    verify_core_archive(stage,options.archive)
    source_root=options.workspace.resolve()
    out=options.output.resolve()
    if out.exists():raise SystemExit('Choose a new output directory to protect prior results.')
    out.mkdir(parents=True)
    with zipfile.ZipFile(options.archive) as archive:
        for member in archive.namelist():
            parts=pathlib.PurePosixPath(member)
            if parts.is_absolute() or '..' in parts.parts:raise SystemExit('Invalid archive member path')
        archive.extractall(out)
    work=out/f'WorldEvidence_PLA05{stage.upper()}'
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl')
    if stage=='c':
        shutil.copy2(source_root/'experiments/pla05c/restore_missing.py',work/'restore_missing.py')
        commands=['check_fast.py','resume.py','restore_missing.py','verify.py','aggregate.py']
    else:
        shutil.copy2(source_root/'experiments/pla05b/resume_nontrivial.py',work/'resume_nontrivial.py')
        commands=['extension.py','resume_nontrivial.py','extra_verify.py','sequential_extension.py','verify_sequential_extension.py']
    for cmd in commands:
        with (out/f'{cmd}.log').open('w') as log:
            subprocess.run([sys.executable,'-u',cmd],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    records=[]
    for line in (work/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1);name=name.strip().removeprefix('./');file=work/name
        observed=sha(file) if file.is_file() else None
        records.append({'file':name,'expected':digest,'actual':observed,'status':'exact' if digest==observed else 'different' if observed else 'missing'})
    (out/'verification.json').write_text(json.dumps(records,indent=2))
    print('Verification saved:',out/'verification.json')
    print({s:sum(x['status']==s for x in records) for s in ['exact','different','missing']})
if __name__=='__main__': main()
