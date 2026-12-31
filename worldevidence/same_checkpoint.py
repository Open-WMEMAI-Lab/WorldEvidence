"""Audit same-checkpoint evidence effects from existing decision records."""
import argparse,csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np

FIELDS=('utility','success','privileged','bayes','evidence_gap','model_gap')
MODES=('blind','history'); SEEDS=(11,22,33)
V3='403c4a32de7917ea74af9bb9752de2dd65d47c501bfe85ee2fcd316375f80f57'
V4='6e0a46d750c10a2f9129c3a70563245289fde61003dba87793a0529363e25e5e'
def digest(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def interval(x):
    x=np.asarray(x); rng=np.random.default_rng(20261126)
    v=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),lo=float(np.quantile(v,.025)),hi=float(np.quantile(v,.975)))
def analyze(records,m,split):
    C=m['design'][split][1]; P=m['probes']; K=m['budgets']; G=len(m['offsets'])
    x=np.full((2,3,C,len(P),len(K),G,len(FIELDS)),np.nan); seen=np.zeros(x.shape[:-1],bool)
    for r in records:
        if r['split']!=split: raise ValueError('Wrong split')
        c,g=int(r['context']),int(r['goal'])
        if not 0<=c<C or not 0<=g<G: raise ValueError('Invalid context/goal')
        key=(MODES.index(r['mode']),SEEDS.index(int(r['seed'])),c,P.index(int(r['probe'])),K.index(int(r['budget'])),g)
        if seen[key]: raise ValueError('Duplicate record')
        seen[key]=True; x[key]=[float(r[k]) for k in FIELDS]
    if not seen.all() or not np.isfinite(x).all(): raise ValueError('Incomplete/nonfinite records')
    u,s,v,b,e,d=np.moveaxis(x,-1,0)
    if min(u.min(),s.min(),b.min(),v.min()) < -1e-10 or max(u.max(),s.max(),b.max(),v.max())>1+1e-10: raise ValueError('Out-of-range scores')
    np.testing.assert_allclose(v-b,e,atol=1e-10,rtol=0)
    np.testing.assert_allclose(b-u,d,atol=1e-10,rtol=0)
    if e.min() < -1e-10 or d.min() < -1e-10: raise ValueError('Oracle bound violated')
    np.testing.assert_allclose(x[...,2:5],np.broadcast_to(x[0:1,0:1,...,2:5],x[...,2:5].shape),atol=1e-10,rtol=0)
    # Mean over goals, probes, and training seeds, keeping context as the unit.
    j=K.index(40); zero=K.index(0); idle=P.index(0); active=[i for i,p in enumerate(P) if p!=0]
    def vals(mode,probes,k): return np.take(x[mode,:,:,:,k,:,:],probes,axis=2).mean((2,3))
    h=vals(1,active,j); hi=vals(1,[idle],j); h0=vals(1,active,zero); bl=vals(0,active,j)
    contrasts={'same_history_active_minus_idle':h-hi,'same_history_active_minus_zero':h-h0,'same_history_idle_minus_zero':hi-h0,'history_minus_blind':h-bl,'history_at_zero_minus_blind':h0-bl}
    result={name:{f:interval(y.mean(0)[:,i]) for i,f in enumerate(FIELDS[:2])} for name,y in contrasts.items()}
    result['same_history_active_minus_idle']['utility_by_training_seed']={str(seed):float(y.mean()) for seed,y in zip(SEEDS,contrasts['same_history_active_minus_idle'][...,0])}
    result['active_history_gap']={f:interval(h.mean(0)[:,i]) for i,f in enumerate(FIELDS) if f in ('evidence_gap','model_gap')}
    return result,int(seen.sum())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--evaluation',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    digest_eval=digest(a.evaluation)
    if digest_eval not in (V3,V4): raise ValueError('Not the original completed evaluation archive')
    m=json.loads((a.data/'manifest.json').read_text()); ds=digest(a.data/'manifest.json')
    result={}; count=0
    with zipfile.ZipFile(a.evaluation) as z:
        done=json.loads(z.read('complete.json'))
        if done['data_manifest_sha']!=ds: raise ValueError('Manifest mismatch')
        for split in m['design']:
            if split in ('train','validation'): continue
            name=f'{split}.csv' if digest_eval==V3 else f'{split}-neural.csv'
            with z.open(name) as f: report,n=analyze(csv.DictReader(io.TextIOWrapper(f)),m,split)
            result[split]=report; count+=n
            print(split,report['same_history_active_minus_idle']['utility'],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(status='retrospective_same_checkpoint_analysis',data_manifest_sha=ds,evaluation_sha=digest_eval,neural_rows=count,results=result),indent=2,allow_nan=False))
if __name__=='__main__': main()
