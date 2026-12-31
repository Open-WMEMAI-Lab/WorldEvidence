"""Resume original locked CPU jobs with validated C macro. Retain any completed records."""
from run import *
import run, physics, fast
physics.macro=fast.macro;run.macro=fast.macro
if __name__=='__main__':
    alljobs=[(1500000+i,c,a) for c in COHORTS for i in range(12) for a in ['immediate','direct','witness','exact_immediate','exact_recovery']]
    jobs=[];existing=0
    for seed,c,a in alljobs:
        f=ROOT/'closed'/c/a/f'{seed}.npz'
        if f.exists():
            try:
                with np.load(f) as d:assert d['records'].shape==(64,32) and d['traces'].shape==(64,40,10) and d['stages'].shape==(8,4)
                existing+=1;continue
            except Exception:
                f.rename(f.with_suffix('.incomplete'))
        jobs.append((seed,c,a))
    print('existing valid',existing,'remaining',len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i,r in enumerate(ex.map(closed,jobs,chunksize=1)):
            if i%24==0:print('resumed',i+1,r,flush=True)
    print('completed all',len(alljobs),flush=True)
