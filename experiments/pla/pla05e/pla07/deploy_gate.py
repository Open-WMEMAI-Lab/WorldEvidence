from native_budget import *
from branches import render_features,set_regime,make_env
import joblib
P=json.loads((ROOT/'deploy_protocol.json').read_text())
A=json.loads((ROOT/'branch_analysis.json').read_text())
tree=joblib.load(ROOT/'paired_benefit_tree.joblib')
def go(seed,c,mode,m,pre,post,g0):
 torch.manual_seed(seed); e,obs,info,kp0=make_env(seed);m.reset();initial=np.r_[info['pos_agent'],info['block_pose']]
 chosen=0;acts=[];err=[];rows=[]
 with torch.inference_mode():
  for t in range(200):
   set_regime(e,t,c,kp0);query=t in [0,100];score=np.nan
   if t in [16,35,55,80]:
    i=[16,35,55,80].index(t)
    x=np.r_[obs['agent_pos'],np.asarray(err[-4:]),np.asarray(acts[-4:]).flatten(),render_features(obs)]
    if mode=='fixed':select=i in [1,3]
    elif mode=='tracking':score=float(x[2:6].mean());select=score>=A['thresholds']['tracking']
    else:score=float(tree.predict(x.reshape(1,-1))[0]);select=score>=A['thresholds']['benefit_tree']
    if chosen<2 and (select or 4-i==2-chosen):query=True;chosen+=1
   if query:m.reset()
   a=post(m.select_action(pre(batch(obs,c)))).detach().cpu().squeeze(0).numpy();a=np.clip(a,0,512)
   pos=obs['agent_pos'].copy();obs,r,_,_,info=e.step(a);res=np.linalg.norm(obs['agent_pos']-pos-g0*(a-pos));err.append(res);acts.append(a)
   rows.append(np.r_[a,info['pos_agent'],info['block_pose'],r,info['coverage'],int(info['is_success']),info['n_contacts'],int(query),res,score])
 e.close();z=np.stack(rows);assert chosen==2 and z[:,11].sum()==4;return z,initial
def main():
 torch.set_num_threads(2);g0,_,_=gain_source();m,pre,post,_=load('act','cpu')
 out=ROOT/'deploy';out.mkdir(exist_ok=True)
 for s in P['test_seeds']:
  for c in P['conditions']:
   for mode in P['methods']:
    p=out/f'{s}_{c}_{mode}.npz'
    if p.exists():continue
    z,init=go(s,c,mode,m,pre,post,g0)
    np.savez_compressed(p,trace=z,initial=init)
    print(s,c,mode,'final',z[-1,8],'max',z[:,8].max(),'queries',np.flatnonzero(z[:,11]).tolist(),flush=True)
if __name__=='__main__':main()
