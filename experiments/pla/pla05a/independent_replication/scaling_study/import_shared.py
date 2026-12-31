"""Import protocol-identical executed controls; audit exact source identity and actions."""
import json,sys,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from experiment import SCALE_COHORTS, GUARD_COHORTS, SCALE_ARMS, seeds, guard_action, hashfile, results
from replicate import SEQ, History, transition,track_score,learned_anticipate
from physics import ACTIONS,make_model,start,state
PARENT=ROOT.parent
def record_states(z):
    tr=z['traces'];params=z['params'];domain=str(z['domain'])
    s0=state(start(make_model(params[SEQ[0]],domain),z['initial']))
    end=np.c_[tr[:,-1,1:3],tr[:,-1,4:6]]
    return np.vstack((s0,end[:-1])),end
def scaling_policy(z,w,arm,c):
    starts,ends=record_states(z);length=int(z['length']);pause=int(z['pause'])
    h=History(w['bank'],w['pooled'],w['scale']);queue=[]
    for i,s in enumerate(starts):
        j,k=divmod(i,length);cue=int(z['order'][SEQ[j]]);g=z['goals'][j]
        np.testing.assert_array_equal(h.prob,z['belief'][i])
        if k>=length-pause:a=0
        elif arm=='online_anticipation' and k==length-pause-2:
            pair=learned_anticipate(s,h.model(arm,cue),g,pause);a=pair[0];queue=[pair[1]]
        elif queue:a=queue.pop(0)
        else:
            model=h.model(arm,cue);pred=transition(np.broadcast_to(s,(17,4)),np.arange(17),model)
            a=int(np.argmin(np.nan_to_num(track_score(s,pred,g),nan=1e9,posinf=1e9)))
        assert int(a)==z['actions'][i],(c,arm,i,a,z['actions'][i])
        h.update(s,a,ends[i],True)
    return np.zeros((len(starts),5),int)
def soft_policy(z,w,c):
    starts,ends=record_states(z);length=int(z['length']);pause=int(z['pause'])
    h=History(w['bank'],w['pooled'],w['scale']);diagnostics=[]
    for i,s in enumerate(starts):
        j,k=divmod(i,length);cue=int(z['order'][SEQ[j]])
        np.testing.assert_array_equal(h.prob,z['belief'][i])
        if k>=length-pause:a=0;diag=np.zeros(5,int)
        else:a,diag=guard_action(s,h.model('markov_tracker',cue),z['goals'],j,k,length,pause,False)
        assert int(a)==z['actions'][i],(c,i,a,z['actions'][i])
        np.testing.assert_array_equal(diag[[0,2,3]],z['planner'][i])
        diagnostics.append(diag);h.update(s,a,ends[i],False)
    return np.array(diagnostics)
def import_one(job):
    out,kind,c,a,src,dst=job
    key=str(dst.relative_to(out))
    with np.load(out/'weights_9600.npz') as wf:weights={k:wf[k] for k in ('bank','pooled','scale')}
    with np.load(src) as sf:z={k:sf[k] for k in sf.files}
    if kind=='scaling':diag=scaling_policy(z,weights,a,c)
    else:diag=soft_policy(z,weights,c)
    exists=dst.exists()
    if exists:
        with np.load(dst) as df:
            for k in ('initial','params','order','goals','stages','actions','traces','belief'):
                np.testing.assert_array_equal(df[k],z[k])
            np.testing.assert_array_equal(df['guard_diagnostics'],diag)
    else:
        keys=['initial','params','order','goals','stages','actions','traces','belief','domain','length','pause']
        vals={k:z[k] for k in keys};vals['guard_diagnostics']=diag
        dst.parent.mkdir(parents=True,exist_ok=True);tmp=dst.with_suffix('.tmp.npz');np.savez_compressed(tmp,**vals);tmp.replace(dst)
    return {'kind':kind,'cohort':c,'arm':a,'source':str(src.relative_to(PARENT)),'source_sha256':hashfile(src),'target':key,'target_sha256':hashfile(dst),'policy_action_checks':len(z['actions']),'independently_executed_duplicate_matches_source_exactly':exists,'counted_as_new_independent_context':False}

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'run');p.add_argument('--allow-pending',action='store_true');p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    out=args.out.resolve();srcs=[]
    for c in SCALE_COHORTS:
        for a in SCALE_ARMS:
            for seed in seeds(c):
                src=PARENT/'run/episodes'/c/a/f'{seed}.npz'
                dst=out/'episodes/scaling'/c/'9600'/a/f'{seed}.npz'
                srcs.append(('scaling',c,a,src,dst))
    for c in GUARD_COHORTS:
        for seed in seeds(c):
            src=PARENT/'depth_study/run/episodes'/c/'markov_h10'/f'{seed}.npz'
            dst=out/'episodes/guard'/c/'9600'/'soft_guard'/f'{seed}.npz'
            srcs.append(('guard',c,'soft_guard',src,dst))
    recpath=out/'shared_controls.json';records=json.loads(recpath.read_text())['records'] if recpath.exists() else []
    old={r['target']:r for r in records}
    pending=[];jobs=[]
    for kind,c,a,src,dst in srcs:
        key=str(dst.relative_to(out))
        if key in old:
            assert src.exists() and hashfile(src)==old[key]['source_sha256']
            assert dst.exists() and hashfile(dst)==old[key]['target_sha256']
            continue
        if not src.exists():pending.append(str(src.relative_to(PARENT)));continue
        jobs.append((out,kind,c,a,src,dst))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures=[executor.submit(import_one,job) for job in jobs]
        for n,future in enumerate(as_completed(futures),1):
            record=future.result();records.append(record);old[record['target']]=record
            records.sort(key=lambda r:r['target'])
            recpath.write_text(json.dumps({'records':records,'pending':pending},indent=2)+'\n')
            if n%12==0 or n==len(futures):print(f'{n}/{len(futures)} shared-control records verified',flush=True)
    recpath.write_text(json.dumps({'records':records,'pending':pending},indent=2)+'\n')
    print(json.dumps({'shared_controls_verified':len(records),'matched_duplicate_executions':sum(r['independently_executed_duplicate_matches_source_exactly'] for r in records),'macro_action_checks':sum(r['policy_action_checks'] for r in records),'pending':pending},indent=2))
    results(out)
    if pending and not args.allow_pending:raise SystemExit('Incomplete shared source controls.')
if __name__=='__main__':main()
