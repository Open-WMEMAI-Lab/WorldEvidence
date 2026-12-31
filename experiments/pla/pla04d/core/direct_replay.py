"""Independent explicit mj_step rerun of selected policy actions, full raw state and sensor output."""
import json
import pandas as pd,numpy as np,mujoco
from generate import ROOT,load,PROBES,ACTIONS
from contact import model,initial,N,PULSE,DT
def run(m,start,warm,target):
    d=mujoco.MjData(m);mujoco.mj_setState(m,d,start,mujoco.mjtState.mjSTATE_FULLPHYSICS);d.qacc_warmstart[:]=warm
    states=np.empty((N,len(start)));sensors=np.empty((N,m.nsensordata))
    for i in range(N):
        d.ctrl[0]=target if i<PULSE else 0
        mujoco.mj_step(m,d);mujoco.mj_getState(m,d,states[i],mujoco.mjtState.mjSTATE_FULLPHYSICS);sensors[i]=d.sensordata
    disp=np.diff(np.r_[start[3],states[:,3]])
    return states,sensors,np.abs(sensors[:,0]*disp).sum(),sensors[:,1].max()
def main():
    f=pd.read_csv(ROOT/'evaluation.csv');f=f[(f['lambda']==2)&f.policy.isin(['task','entropy','no_probe'])]
    b=pd.read_csv(ROOT/'blind.csv');b=b[b.policy=='task_blind']
    x=pd.concat([f,b],ignore_index=True);checks=0;probes=0;queries=0;out={}
    def check(v):
        nonlocal checks
        assert bool(v),checks;checks+=1
    for sp in ['test_ID','test_shift']:
      for d in load(sp):
        seed=int(d['seed']);g=d['geometry'];sub=x[(x.seed==seed)&(x.old==seed%4)&(x.goal==seed%3)]
        for c,(mass,fr) in enumerate(d['params']):
            m=model(mass,fr,*g);s,w=initial(m)
            selected=sub[sub.current==c][['probe','action']].drop_duplicates()
            for p in sorted(selected.probe.unique()):
                st,se,wo,pe=run(m,s,w,PROBES[p]);check(np.array_equal(st,d['probe_state'][c,p]));check(np.array_equal(se,d['probe_sensor'][c,p]));check(wo==d['probe_work'][c,p]);check(pe==d['probe_peak'][c,p]);probes+=1
                prefix=f'{seed}_{c}_{p}';out[prefix+'_probe_state']=st;out[prefix+'_probe_sensor']=se
                for a in sorted(selected[selected.probe==p].action.unique()):
                    if a==len(ACTIONS):continue
                    qs,ss,qw,qp=run(m,st[-1],np.zeros(m.nv),ACTIONS[a])
                    check(np.array_equal(qs[9::10],d['query_state'][c,p,a]));check(np.array_equal(ss[9::10],d['query_sensor'][c,p,a]));check(qw==d['query_work'][c,p,a]);check(qp==d['query_peak'][c,p,a]);queries+=1
                    out[prefix+f'_{a}_state']=qs;out[prefix+f'_{a}_sensor']=ss
    np.savez_compressed(ROOT/'direct_replay_raw.npz',**out)
    res=dict(checks_passed=checks,explicit_step_probe_replays=probes,explicit_step_query_replays=queries,selection='old=seed%4, goal=seed%3, all 4 true regimes, all 3 banks; task, entropy, no_probe, task_blind; exact duplicate physical trajectories removed',gpu=False)
    (ROOT/'direct_replay_results.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
if __name__=='__main__':main()
