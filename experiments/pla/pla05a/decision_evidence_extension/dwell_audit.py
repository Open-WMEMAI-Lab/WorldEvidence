"""Continuous dwell and constraint-type audit from original raw integration states."""
from pathlib import Path
from io import BytesIO
import zipfile,json,argparse
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
def audit(z):
    tr=z['traces'];n=int(z['length']);q=int(z['pause']);goals=z['goals'];stages=z['stages']
    # full motor-off period, not merely final frame. Includes all 30 microsteps per macro.
    a=tr.reshape(8,n,30,7);hold=a[:,-q:]
    radius=np.linalg.norm(hold[...,1:3]-goals[:,None,None,:],axis=-1);speed=np.linalg.norm(hold[...,4:6],axis=-1)
    pos=(radius<=.055).all(axis=(1,2));vel=(speed<=.14).all(axis=(1,2));safe=~stages[:,2:5].astype(bool).any(1)
    # strict continuous occupancy and motion tolerance, plus stage constraints.
    dwell=pos&vel&safe
    # verify risk category recomputation in archived full trajectories
    pp=a[...,1:3];vv=a[...,4:6]
    zones=(abs(pp[...,0])<.042)&(abs(pp[...,1])<.065)
    outer=(abs(pp[...,0])>.50)|(abs(pp[...,1])>.29)
    fast=np.linalg.norm(vv,axis=-1)>.75
    actual=np.stack([zones.any((1,2)),outer.any((1,2)),fast.any((1,2))],axis=-1)
    assert np.array_equal(actual,stages[:,2:5].astype(bool))
    return np.array([pos.mean(),dwell.mean(),dwell.all(),stages[:,6].mean(),stages[:,6].all(),*actual.any(0),*actual.mean(0)])
def summarize(records):
    metrics=['full_hold_position_fraction','full_hold_safe_position_speed_fraction','all_eight_full_hold_safe','posthold_safe_stage','all_eight_posthold_safe','episode_zone_violation','episode_outer_violation','episode_speed_violation','stage_zone_violation','stage_outer_violation','stage_speed_violation']
    res={}
    for c,arms in records.items():
        res[c]={}
        for a,byseed in arms.items():
            k=sorted(byseed);x=np.array([byseed[s] for s in k]);res[c][a]={'n':len(k),'mean':x.mean(0).tolist()}
            if a=='endpoint':continue
            if 'endpoint' in arms:
                base=arms['endpoint'];assert set(k)==set(base);d=x-np.array([base[s] for s in k]);mu=d.mean(0);half=t.ppf(.975,len(d)-1)*d.std(0,ddof=1)/np.sqrt(len(d));res[c][a+'_minus_endpoint']={'mean':mu.tolist(),'low':(mu-half).tolist(),'high':(mu+half).tolist()}
    return {'metrics':metrics,'results':res}
def main():
    p=argparse.ArgumentParser();p.add_argument('--old',action='store_true');p.add_argument('--old-dir',type=Path,default=ROOT.parent/'rebuttal_evidence');p.add_argument('--new',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows={}
    if a.old:
        for c in ('nominal','parameter','compound'):
            rows[c]={}
            with zipfile.ZipFile(a.old_dir/('pause_'+c+'.zip')) as f:
                for name in f.namelist():
                    path=Path(name);seed=int(path.stem)
                    if seed<95700:continue
                    method=path.parent.name
                    with np.load(BytesIO(f.read(name))) as z:rows[c].setdefault(method,{})[seed]=audit(z)
    if a.new:
        for f in (a.new/'episodes').glob('*/*/*.npz'):
            c=f.parent.parent.name;method=f.parent.name;seed=int(f.stem)
            if seed<97700:continue
            with np.load(f) as z:rows.setdefault(c,{}).setdefault(method,{})[seed]=audit(z)
    res=summarize(rows);a.out.write_text(json.dumps(res,indent=2)+'\n')
    for c,ar in res['results'].items():
        print(c)
        for name,v in ar.items():
            if 'n' in v:print(name,[round(x,4) for x in v['mean'][:8]])
if __name__=='__main__':main()
