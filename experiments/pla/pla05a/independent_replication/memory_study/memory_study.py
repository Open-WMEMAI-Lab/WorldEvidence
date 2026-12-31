from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import sys, json, argparse, hashlib, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
sys.path.insert(0,str(PARENT))
from physics import ACTIONS, make_model, start, switch, state, features, outputs, step, risk_trace
from native import macro
from replicate import context, SEQ
P=json.loads((ROOT/'protocol.json').read_text())
ARMS=P['methods']; COHORTS=P['cohorts']; HORIZONS=np.array([1,5,10,20]); WD=PARENT/'run/weights.npz'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def update_prob(weights,scale,prob,s,a,nxt):
    x=features(s,ACTIONS[a]);y=outputs(s,nxt)
    ll=-.5*np.sum(((np.einsum('d,kdo->ko',x,weights)-y)/scale)**2,axis=1)
    p=.94*prob+.06/4;log=np.log(p)+np.clip(ll,-30,0)
    p=np.exp(log-log.max());return p/p.sum()
def rls(w,c,x,y,weight=1.):
    z=c@x;gain=weight*z/(.995+weight*x@z)
    return w+np.outer(gain,y-x@w),(c-np.outer(gain,x@c))/.995
def predict(s,a,w):
    y=features(s,ACTIONS[a])@w
    return np.r_[s[:2]+y[:2],y[2:]]
def extract(trace):
    return trace[-1,[1,2,4,5]]
def generate_stream(seed,cohort):
    order,params,domain,init,goals=context(seed,cohort)
    length=44 if 'tether' in cohort or cohort=='compound_ood' else 28
    pause=6 if cohort=='compound_ood' else 4
    models=[make_model(p,domain) for p in params]
    m=models[SEQ[0]];d=start(m,init)
    initial=state(d);ss=[initial]; actions=[]; traces=[]; mode=[]; cues=[]; risk=[]
    for j,g in enumerate(goals):
        if j and SEQ[j]!=SEQ[j-1]:m=models[SEQ[j]];d=switch(m,d)
        for k in range(length):
            s=state(d)
            if k>=length-pause:a=0
            else:
                f=12*(g-s[:2])-2*s[2:]
                f=f*min(1,3/max(np.linalg.norm(f),1e-8))
                a=int(np.argmin(np.linalg.norm(ACTIONS-f,axis=1)))
            tr,r=macro(m,d,a,True);actions.append(a);traces.append(tr);ss.append(state(d));mode.append(int(SEQ[j]));risk.append(r)
            cue=int(order[SEQ[j]])
            cues.append((cue+1)%4 if cohort=='cue_shift' else cue)
    return dict(order=order,params=params,domain=domain,init=init,goals=goals,length=length,pause=pause,stream_states=np.array(ss),stream_actions=np.array(actions),stream_traces=np.array(traces),stream_mode=np.array(mode),stream_cue=np.array(cues),stream_risk=np.array(risk))
def generate_probes(seed,cohort,params,domain,order):
    rng=np.random.default_rng(seed+1000000); models=[make_model(p,domain) for p in params]
    starts=[]; states=[]; actions=[]; traces=[]
    for k,m in enumerate(models):
        for e in range(5):
            init=np.array([rng.choice([-1,1])*rng.uniform(.13,.32),rng.uniform(-.18,.18)])
            d=start(m,init);ss=[state(d)];aa=rng.integers(0,17,20);tr=[]
            for a in aa:
                v,_=macro(m,d,int(a),True);tr.append(v);ss.append(state(d))
            starts.append(init);states.append(ss);actions.append(aa);traces.append(tr)
    return dict(probe_initial=np.array(starts).reshape(4,5,2),probe_states=np.array(states).reshape(4,5,21,4),probe_actions=np.array(actions).reshape(4,5,20),probe_traces=np.array(traces).reshape(4,5,20,30,7))
def evaluate(data):
    ww=np.load(WD);bank=ww['bank'];pool=ww['pooled'];scale=ww['scale'];dim=bank.shape[1]
    bank_online=bank.copy();pool_online=pool.copy();p_f=np.ones(4)/4;p_o=p_f.copy()
    covb=np.repeat((.2*np.eye(dim))[None],4,axis=0);covp=.2*np.eye(dim)
    s=data['stream_states'];a=data['stream_actions'];m=data['stream_mode'];cue=data['stream_cue'];n=len(a);length=int(data['length'])
    starts=np.arange(0,n-int(HORIZONS[-1])+1,4); effects=np.zeros((len(starts),len(ARMS),dim,4))
    probe_bank=[];probe_pool=[];q=0
    for k in range(n+1):
        if k%length==0:
            probe_bank.append(bank_online.copy());probe_pool.append(pool_online.copy())
        if k==n:break
        if q<len(starts) and k==starts[q]:
            effects[q]=[np.einsum('k,kdo->do',p_f,bank),np.einsum('k,kdo->do',p_o,bank_online),pool,pool_online,bank[int(cue[k])]]
            q+=1
        x=features(s[k],ACTIONS[a[k]]);y=outputs(s[k],s[k+1])
        p_f=update_prob(bank,scale,p_f,s[k],a[k],s[k+1])
        p_o=update_prob(bank_online,scale,p_o,s[k],a[k],s[k+1])
        for b in range(4):bank_online[b],covb[b]=rls(bank_online[b],covb[b],x,y,p_o[b])
        pool_online,covp=rls(pool_online,covp,x,y)
    probe_bank=np.array(probe_bank);probe_pool=np.array(probe_pool)
    assert len(probe_bank)==9
    est=np.repeat(s[starts,None,:],len(ARMS),axis=1); forecasts=np.empty((len(starts),len(ARMS),4,4))
    idx=0
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        for h in range(1,21):
            aa=np.broadcast_to(ACTIONS[a[starts+h-1],None,:],est.shape[:-1]+(2,))
            pred=np.einsum('nad,nado->nao',features(est,aa),effects)
            est=np.concatenate([est[...,:2]+pred[...,:2],pred[...,2:]],axis=-1)
            if h==HORIZONS[idx]:
                forecasts[:,:,idx,:]=est;idx+=1
                if idx==4:break
    target=s[starts[:,None]+HORIZONS[None,:]]
    switched=np.stack([np.any(m[starts[:,None]+np.arange(h)[None,:]]!=m[starts,None],axis=1) for h in HORIZONS],axis=1)
    # Vectorize the same independent probe evaluations across context-local trials.
    # Each probe carries its own posterior. Weights remain frozen; no cross-probe state.
    pr=data['probe_states'].reshape(20,21,4)
    pa=data['probe_actions'].reshape(20,20)
    order=np.repeat(data['order'],5)
    if str(data['cohort'])=='cue_shift':order=(order+1)%4
    qp=pr[:,:-1];qn=pr[:,1:]
    px=features(qp,ACTIONS[pa]);py=np.concatenate([qn[...,:2]-qp[...,:2],qn[...,2:]],axis=-1)
    out=np.empty((9,len(ARMS),20,16,4))
    def batch_belief(prob,w,x,y):
        ll=-.5*np.sum(((np.einsum('nd,kdo->nko',x,w)-y[:,None,:])/scale[None,:,:])**2,axis=2)
        prior=.94*prob+.06/4
        log=np.log(prior)+np.clip(ll,-30,0)
        p=np.exp(log-log.max(1,keepdims=True))
        return p/p.sum(1,keepdims=True)
    for c in range(9):
        b_o=probe_bank[c];p_o=probe_pool[c]
        probf=np.full((20,4),.25);probo=probf.copy()
        for j in range(20):
            x=px[:,j];y=py[:,j]
            if j>=4:
                # [trial, method, feature, output]
                choices=np.stack([np.einsum('nk,kdo->ndo',probf,bank),np.einsum('nk,kdo->ndo',probo,b_o),np.broadcast_to(pool,(20,dim,4)),np.broadcast_to(p_o,(20,dim,4)),bank[order]],axis=1)
                pred=np.einsum('nd,nado->nao',x,choices)
                pred[...,:2]+=pr[:,j,None,:2]
                out[c,:,:,j-4,:]=pred.transpose(1,0,2)
            probf=batch_belief(probf,bank,x,y)
            probo=batch_belief(probo,b_o,x,y)
    out=out.reshape(9,len(ARMS),4,5,16,4)
    return dict(probe_pred=out,probe_online_bank=probe_bank,probe_online_pool=probe_pool,forecast_pred=forecasts,forecast_target=target,forecast_start=starts,forecast_switched=switched,forecast_weights=effects)
def job(args):
    output,cohort,seed=args;output=Path(output);path=output/cohort/f'{seed}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    data=generate_stream(seed,cohort);data.update(seed=seed,cohort=cohort)
    data.update(generate_probes(seed,cohort,data['params'],data['domain'],data['order']))
    data.update(evaluate(data))
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**data);tmp.replace(path)
    return cohort,seed
def interval(x):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if len(x)<2:return dict(n=len(x),mean=float(x.mean()) if len(x) else None,ci95=[None,None])
    m=x.mean();r=t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(n=len(x),mean=float(m),ci95=[float(m-r),float(m+r)])
def metrics(z):
    pr=z['probe_pred'];truth=z['probe_states'][:,:,5:,:]
    err=np.linalg.norm(pr[...,:2]-truth[None,None,...,:2],axis=-1)*1000 # [checkpoint,arm,mode,probe,step]
    ep=np.mean(err,axis=(2,3,4));mode=np.mean(err,axis=(3,4))
    fp=z['forecast_pred'];ft=z['forecast_target'][:,None,:,:]
    with np.errstate(over='ignore',invalid='ignore'):
        errp=np.linalg.norm(fp[...,:2]-ft[...,:2],axis=-1)*1000
        errv=np.linalg.norm(fp[...,2:]-ft[...,2:],axis=-1)
    nonfinite=(~np.isfinite(fp).all(-1))|(~np.isfinite(errp))|(~np.isfinite(errv))
    extreme=nonfinite|(errp>1000)|(errv>2)
    switch=z['forecast_switched']
    med=np.full((2,len(ARMS),4),np.nan);rate=med.copy();nf=med.copy();counts=np.zeros((2,4),dtype=int)
    for sw in range(2):
        for h in range(4):
            take=switch[:,h]==sw;counts[sw,h]=sum(take)
            if not sum(take):continue
            for arm in range(len(ARMS)):
                vals=errp[take,arm,h];finite=vals[np.isfinite(vals)]
                med[sw,arm,h]=np.median(finite) if len(finite) else np.nan
                rate[sw,arm,h]=extreme[take,arm,h].mean();nf[sw,arm,h]=nonfinite[take,arm,h].mean()
    return ep,mode,med,rate,nf,counts
def finite_mean(x):
    x=np.asarray(x,float);valid=np.isfinite(x);return np.divide(np.where(valid,x,0).sum(axis=0),valid.sum(axis=0),out=np.full(x.shape[1:],np.nan),where=valid.sum(axis=0)>0)
def summarize(root):
    results={}
    for c in COHORTS:
        paths=sorted((root/c).glob('*.npz'));paths=[p for p in paths if not p.name.endswith('.tmp.npz')]
        if not paths:continue
        rows=[]
        for p in paths:
            with np.load(p) as z:rows.append(metrics(z))
        ep,mode,med,rate,nf,counts=[np.array(v) for v in zip(*rows)]
        d={'contexts':len(paths),'retention':{},'forecast':{},'paired_online_minus_frozen_change':{}}
        for i,a in enumerate(ARMS):
            row=ep[:,:,i];d['retention'][a]={'checkpoint_mean_mm':row.mean(0).tolist(),'pre_to_post_mm':interval(row[:,-1]-row[:,0]),'first_active_mode_checkpoint_mm':mode[:,:,i,0].mean(0).tolist()}
            d['forecast'][a]={'no_switch':{'context_median_mm_mean':finite_mean(med[:,0,i,:]).tolist(),'context_extreme_rate_mean':finite_mean(rate[:,0,i,:]).tolist(),'context_nonfinite_rate_mean':finite_mean(nf[:,0,i,:]).tolist(),'windows':counts[:,0].sum(0).tolist()},'switch':{'context_median_mm_mean':finite_mean(med[:,1,i,:]).tolist(),'context_extreme_rate_mean':finite_mean(rate[:,1,i,:]).tolist(),'context_nonfinite_rate_mean':finite_mean(nf[:,1,i,:]).tolist(),'windows':counts[:,1].sum(0).tolist()}}
        for x,y in [(1,0),(3,2)]:d['paired_online_minus_frozen_change'][ARMS[x]]=interval((ep[:,-1,x]-ep[:,0,x])-(ep[:,-1,y]-ep[:,0,y]))
        results[c]=d
    def clean(o):
        if isinstance(o,dict):return {k:clean(v) for k,v in o.items()}
        if isinstance(o,(tuple,list)):return [clean(v) for v in o]
        if isinstance(o,float) and not np.isfinite(o):return None
        return o
    return clean(results)
def main():
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=ROOT/'runs');a.add_argument('--workers',type=int,default=2);args=a.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lineage={str(p.relative_to(PARENT)):sha(p) for p in [PARENT/'physics.py',PARENT/'native.py',PARENT/'replicate.py',WD,PARENT/'run/train.npz',PARENT/'run/development.npz']}
    (out/'lineage.json').write_text(json.dumps(lineage,indent=2)+'\n')
    jobs=[(str(out),c,s) for c in COHORTS for s in P['seeds_compound' if c=='compound_ood' else 'seeds_nominal']]
    existing=[j for j in jobs if (out/j[1]/f'{j[2]}.npz').exists()]
    todo=[j for j in jobs if j not in existing];t0=time.time()
    print(f'{len(existing)} preserved; {len(todo)} pending',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,(c,s) in enumerate(ex.map(job,todo),1):
            if i%6==0:print(f'{i}/{len(todo)} {c}/{s} {time.time()-t0:.1f}s',flush=True)
    results=summarize(out)
    (out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print(f'{sum(x["contexts"] for x in results.values())} verified-by-execution contexts; {time.time()-t0:.1f}s',flush=True)
if __name__=='__main__':main()
