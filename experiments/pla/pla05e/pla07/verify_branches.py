from branches import *
import json
count=0;steps=0;errmax=0;g0,_,_=gain_source()
def check(x):
 global count
 assert x;count+=1
for seed in P['source_seeds']+P['test_seeds']:
 for c in P['conditions']:
  d=np.load(ROOT/'branches'/f'{seed}_{c}.npz');f,y,st,act,tr,cmd,images=[d[k] for k in ['features','outcomes','prefix_states','prefix_actions','branches','candidate_actions','images']]
  check(f.shape==(4,206));check(y.shape==(4,2));check(st.shape==(101,6));check(act.shape==(100,2));check(tr.shape==(8,15,6));check(np.array_equal(y,tr[:,-1,-1].reshape(4,2)))
  # Replay all prefixes, physical states, image features and candidate actions.
  for j,t in enumerate(P['branch_times']):
   for mode in range(2):
    e,ob,inf,k=make_env(seed);errors=[];records=[]
    for n,a in enumerate(act[:t]):
     set_regime(e,n,c,k);x=ob['agent_pos'].copy();ob,_,_,_,inf=e.step(a);errors.append(np.linalg.norm(ob['agent_pos']-x-g0*(a-x)))
     check(np.max(np.abs(state(inf)-st[n+1]))<1e-9)
    check(np.array_equal(ob['pixels'],images[j]));check(np.max(np.abs(np.r_[ob['agent_pos'],errors[-4:],act[t-4:t].flatten(),render_features(ob)]-f[j]))<1e-9)
    for n,a in enumerate(cmd[2*j+mode],start=t):
     set_regime(e,n,c,k);ob,_,_,_,inf=e.step(a);records.append(state(inf))
    err=float(np.max(np.abs(np.asarray(records)-tr[2*j+mode])));check(err<1e-8);errmax=max(errmax,err);steps+=t+15
    e.close()
print(json.dumps({'contexts':96,'branches':768,'replayed_steps':steps,'assertions':count,'max_abs_error':errmax},indent=2))
(ROOT/'branch_verify.json').write_text(json.dumps({'contexts':96,'branches':768,'replayed_steps':steps,'assertions':count,'max_abs_error':errmax},indent=2))
