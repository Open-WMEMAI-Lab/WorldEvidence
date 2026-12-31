"""Re-execute missing PLA05C trace jobs with the original functions and frozen models."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import allocation, bank
from run import COHORTS
ROOT=Path(__file__).resolve().parent

def missing(tasks, path):
    return [x for x in tasks if not path(x).is_file()]

def run_jobs(title,fn,jobs):
    print(title,'remaining',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,res in enumerate(ex.map(fn,jobs,chunksize=1),1):
            if i%12==0 or i==len(jobs):print(title,i,'/',len(jobs),flush=True)

def collect_path(x): return ROOT/'collection'/x[1]/f'{x[0]}.npz'
def alloc_path(x): return ROOT/'allocation_closed'/x[1]/x[2]/f'{x[0]}.npz'
def bank_path(x): return ROOT/'bank_closed'/x[1]/x[2]/f'{x[0]}.npz'
if __name__=='__main__':
    collect=[(1600000+i,'ID') for i in range(30)]+[(1900000+i,'tether') for i in range(15)]
    run_jobs('collection',allocation.collect_episode,missing(collect,collect_path))
    alloc=[(1800000+i,c,a) for c in COHORTS for i in range(12) for a in ['original','onpolicy_model','random_model']]
    run_jobs('allocation',allocation.closed_ext,missing(alloc,alloc_path))
    bank_jobs=[(2100000+i,c,a) for c in COHORTS for i in range(12) for a in ['nominal','adaptive','robust','exact']]
    run_jobs('bank',bank.run_bank,missing(bank_jobs,bank_path))
    print('All original missing non-primary trace jobs executed.',flush=True)
