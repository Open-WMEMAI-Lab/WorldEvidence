"""Recompute all metrics from archived trajectories. Missing rows remain missing."""
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from native_mpc import objerr,angle,native_success,objsuccess,schedule,CFG
HERE=Path(__file__).parent
P=json.loads((HERE/'followup_protocol.json').read_text())
def paired(rows,budget,a,b):
    v=[]
    for seed in sorted({r['seed'] for r in rows}):
        pairs=[]
        for branch in ['stable','reversal']:
            m={r['arm']:r['final_object_error_px'] for r in rows if r['budget']==budget and r['seed']==seed and r['branch']==branch}
            if a in m and b in m:pairs.append(m[a]-m[b])
        if len(pairs)==2:v.append(float(np.mean(pairs)))
    if not v:return {'n_contexts':0}
    v=np.array(v);rng=np.random.default_rng(304399);boot=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
    return dict(n_contexts=len(v),mean=float(v.mean()),context_effects=v.tolist(),exploratory_ci95=np.percentile(boot,[2.5,97.5]).tolist())
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE/'results');a=p.parse_args()
    valid=[m for m in json.loads((HERE/'paired_goals'/'receipt.json').read_text()) if m['accepted']];seeds={m['seed'] for m in valid}
    expected={(budget,s,br,arm) for budget,ss,arms in [('base',seeds,P['base_arms']+['action_zero','action_random']),('high',P['high_budget_seeds'],P['high_budget_arms'])] for s in ss for br in ['stable','reversal'] for arm in arms}
    rows=[];seen=set()
    for f in sorted(a.root.glob('*/*/*/*/result.json')):
        r=json.loads(f.read_text());budget=f.relative_to(a.root).parts[0];key=(budget,r['seed'],r['branch'],r['arm']);assert key in expected and key not in seen,key;seen.add(key)
        with np.load(f.parent/'evidence.npz') as z:
            s,g=z['states'],z['goal'];n=len(z['actions']);assert n==r['raw_actions'] and len(s)==n+1 and np.isfinite(s).all()
            assert abs(objerr(s[-1],g)-r['final_object_error_px'])<1e-5
            assert abs(angle(s[-1,4],g[4])-r['final_object_angle_rad'])<1e-7
            assert native_success(s[-1],g)==r['native_success'] and objsuccess(s[-1],g)==r['object_success']
            with np.load(HERE/'paired_goals'/f"{r['seed']}.npz") as d:
                np.testing.assert_array_equal(g,d['goal_state']);np.testing.assert_allclose(s[0],d['init'],rtol=0,atol=1e-5)
            for t,phys in enumerate(z['physics']):assert abs(phys[2]-CFG['mechanisms'][schedule(t,r['branch'])]['damping'])<1e-8
        rows.append({k:r[k] for k in ['seed','shape','branch','arm','raw_actions','final_object_error_px','final_object_angle_rad','native_success','object_success','initial_object_error_px','contacts']}|{'budget':budget,'wall_s':r.get('wall_s')})
    summary={}
    for budget in ['base','high']:
        summary[budget]={}
        for arm in sorted({r['arm'] for r in rows if r['budget']==budget}):
            rr=[r for r in rows if r['budget']==budget and r['arm']==arm]
            summary[budget][arm]=dict(rows=len(rr),mean_error=float(np.mean([r['final_object_error_px'] for r in rr])),object_success=int(sum(r['object_success'] for r in rr)),native_success=int(sum(r['native_success'] for r in rr)),mean_wall_s=float(np.mean([r['wall_s'] for r in rr])) if rr[0]['wall_s'] is not None else None)
    menu=[]
    for f in sorted((a.root/'menu').glob('*.json')):
        r=json.loads(f.read_text())
        for branch,e in r['true_object_error'].items():
            e=np.array(e)
            with np.load(HERE/'paired_goals'/f"{r['seed']}.npz") as d:np.testing.assert_allclose(e,np.linalg.norm(d[branch][:,-1,2:4]-d['goal_state'][2:4],axis=-1))
            for arm in ['combined','visual','proprio']:
                score=np.array(r[arm]);assert score.shape==(32,) and np.isfinite(score).all()
                idx=int(score.argmin());rho=float(spearmanr(score,e).statistic)
                menu.append(dict(seed=r['seed'],branch=branch,score=arm,chosen_index=idx,oracle_index=int(e.argmin()),selected_error=float(e[idx]),oracle_error=float(e.min()),regret=float(e[idx]-e.min()),random_expected_error=float(e.mean()),spearman=rho if np.isfinite(rho) else None))
    menu_summary={}
    for arm in ['combined','visual','proprio']:
        rr=[r for r in menu if r['score']==arm]
        if rr:menu_summary[arm]={'rows':len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ['selected_error','oracle_error','regret','random_expected_error']},'mean_spearman':float(np.mean([r['spearman'] for r in rr if r['spearman'] is not None])) if any(r['spearman'] is not None for r in rr) else None}
    data=dict(protocol_sha256=hashlib.sha256((HERE/'followup_protocol.json').read_bytes()).hexdigest(),coverage={'expected':len(expected),'completed':len(seen),'missing':[list(k) for k in sorted(expected-seen)],'menu_contexts':len({r['seed'] for r in menu})},summary=summary,paired={k:paired(rows,'base',k,'frozen') for k in ['adajepa','optta']},menu_summary=menu_summary,menu=menu)
    a.root.mkdir(exist_ok=True,parents=True)
    (a.root/'analysis.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    if rows:
        with (a.root/'metrics.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:v for k,v in data.items() if k not in ['menu']},indent=2))
if __name__=='__main__':main()
