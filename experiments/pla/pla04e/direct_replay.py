"""Independent explicit mj_step replay of preselected learned action records."""
import json
import numpy as np,pandas as pd,mujoco
from generate import ROOT,load
from physics import model,initial,N,PULSE
def run(m,start,warm,a):
    d=mujoco.MjData(m);mujoco.mj_setState(m,d,start,mujoco.mjtState.mjSTATE_FULLPHYSICS);d.qacc_warmstart[:]=warm
    q=np.empty((N,len(start)));s=np.empty((N,2))
    for i in range(N):
        d.ctrl[0]=a if i<PULSE else 0.
        mujoco.mj_step(m,d);mujoco.mj_getState(m,d,q[i],mujoco.mjtState.mjSTATE_FULLPHYSICS);s[i]=d.sensordata
    work=np.sum(abs(s[:,0]*np.diff(np.r_[start[5],q[:,5]])));peak=s[:,1].max()
    return q,s,work,peak
def main():
    f=pd.read_csv(ROOT/'decisions.csv');checks=0;count=0;out={}
    for sp in ['ID','shape_OOD','combined_OOD']:
      for d in list(load(sp))[::6]:
        seed=int(d['seed']);par=d['params'];x=f[(f.seed==seed)&f.model.isin(['paired_mlp','balanced_mlp','paired_mlp_masked','paired_mlp_reflection'])&f.offset_index.isin([0,2,4])].copy()
        x=x[x.goal_index==0]
        for w,j,a in x[['width','offset_index','action_index']].drop_duplicates().itertuples(index=False,name=None):
            m=model(*par[:2],par[2+w],d['offsets'][j]);s,wa=initial(m);q,e,wo,pe=run(m,s,wa,d['actions'][a])
            assert np.array_equal(q[29::30],d['query_state'][w,j,a]);assert np.array_equal(e[29::30],d['query_sensor'][w,j,a]);assert wo==d['query_work'][w,j,a];assert pe==d['query_peak'][w,j,a]
            checks+=4;count+=1;key=f'{seed}_{w}_{j}_{a}';out[key+'_state']=q;out[key+'_sensor']=e
    np.savez_compressed(ROOT/'direct_replay_raw.npz',**out)
    z=dict(explicit_step_replays=count,checks=checks,selection='every sixth independent test context; first goal, center/primary/mirror; paired, balanced, masked, reflected models; exact duplicate actions removed')
    (ROOT/'direct_replay_results.json').write_text(json.dumps(z,indent=2)+'\n');print(z,flush=True)
if __name__=='__main__':main()
