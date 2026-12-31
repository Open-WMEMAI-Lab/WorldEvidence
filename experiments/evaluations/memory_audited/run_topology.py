"""Evaluate wrist topology correction on held-out schedules and source cases."""
import argparse,json,hashlib,pathlib,numpy as np
import run_recurrence as r
ORIGINAL=r.controller
def bounded(shadow,x,goal,g):
 candidates=np.array([(a,b) for a in (-1.,-.5,0.,.5,1.) for b in (-1.,-.5,0.,.5,1.)])
 scores=[]
 for a in candidates:
  y=shadow.step(x,a,g,steps=3)
  # The published shoulder is circular; published wrist is mechanically limited.
  diff=goal-y[:2];diff[0]=r.angle(diff[0])
  scores.append(np.sum(diff**2)+.007*np.sum(y[2:]**2)+.0005*np.sum(a*a))
 return candidates[int(np.argmin(scores))]
def main():
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,required=True);p.add_argument('--stop',type=int,required=True);p.add_argument('--out',required=True);a=p.parse_args();assert 10<=a.start<a.stop<=50
 out=pathlib.Path(a.out);out.mkdir(exist_ok=True);s=r.Shadow();q=r.qualify(s);rows=[]
 # Before held-out run, fixed source IDs 10–17, both static and recurring physics, recent-memory estimator unchanged.
 for i in range(a.start,a.stop):
  for kind in ('publisher_values','unseen_values','static'):
   for method in ('wrapped','bounded'):
    r.controller=ORIGINAL if method=='wrapped' else bounded
    d=r.run(s,i,kind,'recent')
    p=r.replay_case(i,kind,d['actions']);assert np.array_equal(p,d['path'])
    f=out/f'{i:02d}-{kind}-{method}.npz';np.savez_compressed(f,**d)
    lim=np.deg2rad(160)
    rows.append(dict(case=i,schedule=kind,method=method,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),wrist_limit_exceed_steps=int((np.abs(p[1:,1])>lim+1e-6).sum()),wrist_limit_max_excess_rad=float(np.maximum(np.abs(p[1:,1])-lim,0).max()),initial_wrapped_mismatch=bool(abs(d['goal'][1]-p[0,1])>np.pi),**r.metrics(d)))
    (out/'partial.json').write_text(json.dumps({'status':'partial','qualification_max_abs':max(q),'rows':rows},indent=2))
    print(rows[-1],flush=True)
 s.close();(out/'complete.json').write_text(json.dumps({'status':'complete requested range','cases':[a.start,a.stop],'qualification_max_abs':max(q),'rows':rows},indent=2))
if __name__=='__main__':main()
