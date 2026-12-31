import pathlib,json,numpy as np
R=pathlib.Path(__file__).resolve().parent; rng=np.random.default_rng(2026122506)
out={}
for task in ['robot_arm_mass','cube_gripper_carry']:
    f=np.load(R/'results'/task/'test_predictions.npz')
    t,c=f['target'],f['current'];dt=t[:,1]-t[:,0]
    denom=np.square(dt).sum(-1);de=np.square(t-c).sum((1,2))
    N=len(t);idx=rng.integers(N,size=(10000,N))
    out[task]={}
    for l,r in [('paired_kernel__clean__correct','history_kernel__clean__correct'),('paired_kernel__clean__correct','paired_kernel__clean__swapped'),('history_kernel__clean__correct','history_kernel__clean__swapped'),('paired_kernel__clean__correct','paired_kernel__dark_history__correct'),('history_kernel__clean__correct','history_kernel__dark_history__correct')]:
        x,y=f[l],f[r]
        dx=x[:,1]-x[:,0];dy=y[:,1]-y[:,0]
        e=(np.square(dx-dt)-np.square(dy-dt)).sum(-1)
        endpoint=(np.square(x-t)-np.square(y-t)).sum((1,2))
        out[task][l+' minus '+r]={}
        for k,(n,d) in {'nre':(e,denom),'endpoint_ratio':(endpoint,de)}.items():
            rt=n[idx].sum(1)/d[idx].sum(1)
            out[task][l+' minus '+r][k]={'difference':float(n.sum()/d.sum()),'paired_bootstrap_95ci':np.quantile(rt,[.025,.975]).tolist()}
(R/'results/ratio_ci.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
