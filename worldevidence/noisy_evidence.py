"""Finite-world Bayes decisions under Gaussian measurement noise on recorded trajectories."""
import argparse,hashlib,io,json
from pathlib import Path
import numpy as np
SIGMAS=(0.,.002,.008,.032); BUDGETS=(0,28,40,72); DRAWS=128

def sha(b):return hashlib.sha256(b).hexdigest()
def interval(x):
    x=np.asarray(x);r=np.random.default_rng(20261126)
    y=x[r.integers(len(x),size=(5000,len(x)))].mean(1)
    return dict(mean=float(x.mean()),lo=float(np.quantile(y,.025)),hi=float(np.quantile(y,.975)))
def value(q,u,s,sigma,rng):
    W,A,G=u.shape;flat=u.reshape(W,-1);m=q.reshape(W,-1)*.002
    vals=[];success=[];var=[]
    for w in range(W):
        if sigma==0:
            p=np.all(m==m[w],axis=1).astype(float)[None,:];p/=p.sum()
        else:
            d=m-m[w];noise=rng.normal(size=(DRAWS,m.shape[1]))
            logits=noise@d.T/sigma-(d*d).sum(1)/(2*sigma*sigma)
            p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
        choice=(p@flat).reshape(-1,A,G).argmax(1)
        v=u[w,choice,np.arange(G)].mean(1);t=s[w,choice,np.arange(G)].mean(1)
        vals.append(v.mean());success.append(t.mean());var.append(v.var(ddof=1)/len(v) if len(v)>1 else 0.)
    return float(np.mean(vals)),float(np.mean(success)),float(np.sqrt(sum(var))/W)
def analyze(data,out):
    m=json.loads((data/'manifest.json').read_text());digest=sha((data/'manifest.json').read_bytes())
    if json.loads((data/'complete.json').read_text())['manifest_sha']!=digest:raise RuntimeError('Manifest mismatch')
    if json.loads((data/'audit.json').read_text())['status']!='recorded_data_audit_passed':raise RuntimeError('Data audit required')
    records=[];summary={}
    for split,(start,count,_) in m['design'].items():
        if split in ('train','validation'):continue
        primary={s:[] for s in SIGMAS}
        for seed in range(start,start+count):
            p=data/split/f'{seed}.npz';blob=p.read_bytes()
            if sha(blob)!=json.loads(p.with_suffix('.json').read_text())['sha256']:raise RuntimeError('Bad shard')
            with np.load(io.BytesIO(blob),allow_pickle=False) as d:
                u,s=d['utility'],d['success'];priv=float(u.max(1).mean());active={sig:[] for sig in SIGMAS}
                for probe in m['probes']:
                    for k in BUDGETS:
                        q=d['q'][:,probe,:k+1].astype(float)
                        for sig in SIGMAS:
                            rng=np.random.default_rng(np.random.SeedSequence([20261126,seed,probe,k]))
                            v,b,se=value(q,u,s,sig,rng)
                            if not 0<=v<=priv+1e-10:raise RuntimeError('Invalid Bayes utility')
                            records.append(dict(split=split,context=seed,probe=probe,budget=k,sigma_m=sig,utility=v,success=b,mc_se=se,privileged=priv,gap=priv-v))
                            if probe!=0 and k==40:active[sig].append(v)
                for sig in SIGMAS:primary[sig].append(np.mean(active[sig]))
        summary[split]={str(sig):{'utility':interval(primary[sig]),'loss_vs_exact':interval(np.asarray(primary[0.])-primary[sig])} for sig in SIGMAS}
        print(split,summary[split],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'records.json').write_text(json.dumps(records,allow_nan=False));(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/'complete.json').write_text(json.dumps(dict(status='recorded_trajectory_gaussian_channel_analysis',data_manifest_sha=digest,records=len(records),draws_per_world=DRAWS,sigmas_m=SIGMAS,budgets=BUDGETS,note='No action logs; fixed original physical trajectories, finite known context prior; Monte Carlo not a hardware or live controller test.'),indent=2))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();analyze(a.data,a.out)
if __name__=='__main__':main()
