"""Generate source-task branches and compare frozen latent-model menus."""
import sys, pathlib,json,hashlib,os,itertools
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
R=ROOT.parent/'preplay_reacher'
sys.path.insert(0,str(R))
from run_native_damping import build, encode, gym, ood, frozen, wrap, sha
import torch
B=25; H=5; ids=list(range(8,20))
def menus(idx):
 rng=np.random.default_rng(241225+idx)
 nine=np.array(list(itertools.product([-1.,0.,1.],repeat=2)))
 fixed=np.broadcast_to(nine[:,None,None,:],(9,H,5,2))
 varied=np.broadcast_to(rng.uniform(-1,1,(16,H,1,2)),(16,H,5,2))
 return np.concatenate((fixed,varied)).astype(np.float64)
def source():
 p=R/'data/reacher_2c_ood_2x_damping.json'
 assert sha(p)=='23a298c05343cd55a57784c72c36df5bf3e88875eb09feea7e45aaec70b0c799'
 return json.loads(p.read_text())
def generate():
 d=source(); rawenv=gym.make(d['env_id'],disable_env_checker=True); raw=rawenv.unwrapped; env=ood.OODReacherWrapper(rawenv)
 probes=np.array([[[.25,-.25]]*5,[[-.25,.25]]*5],np.float64)
 pixels=[]; goals=[]; candidates=[]; err=[]; actual=[]; actual_q=[]; selected_frames=[]
 for ix in ids:
  t=d['tasks'][ix];goal=np.array(t['goal_qpos']);start=np.array(t['start_qpos']);vel=np.array(t['start_qvel'])
  env.reset(seed=6026,options={'state':np.r_[goal,np.zeros(2)]});goals.append(raw.render().copy())
  bank=menus(ix);candidates.append(bank); outcomes=[];qs=[];firstprefix=None;firstq=None;caseframes=[]
  for ai,seq in enumerate(bank):
   env.reset(seed=6026,options={'state':np.r_[start,vel]});env.configure_ood(arc_theta=t['stop_center'],arc_half_ang=t['stop_half'],arc_r_min=t['barrier_r_min'],damping_mult=t['damping_mult'])
   phy=raw.env.physics;assert np.array_equal(phy.data.qpos,start);assert np.array_equal(phy.data.qvel,vel)
   prefix=[raw.render().copy()];prefixq=[phy.data.qpos.copy()]; qpath=[]
   for pr in probes:
    for a in pr:env.step(a)
    prefix.append(raw.render().copy());prefixq.append(phy.data.qpos.copy())
   if firstprefix is None:firstprefix=np.stack(prefix);firstq=np.stack(prefixq)
   else:assert np.array_equal(firstprefix,np.stack(prefix));assert np.array_equal(firstq,np.stack(prefixq))
   qpath=[phy.data.qpos.copy()];f=[prefix[-1]]
   for block in seq:
    for a in block:env.step(a)
    qpath.append(phy.data.qpos.copy())
    if ix==ids[0]:f.append(raw.render().copy())
   qs.append(qpath);outcomes.append(phy.data.qpos.copy())
   if ix==ids[0]:caseframes.append(f)
  pixels.append(firstprefix);actual.append(outcomes);actual_q.append(qs);err.append(np.linalg.norm(wrap(np.array(outcomes)-goal),axis=-1))
  if ix==ids[0]:selected_frames=np.asarray(caseframes)
  print('actual source branch',ix, min(err[-1]),max(err[-1]),flush=True)
 env.close()
 np.savez_compressed(ROOT/'branches.npz',ids=ids,pixels=np.asarray(pixels),goals=np.asarray(goals),bank=np.asarray(candidates),probes=probes,errors=err,terminal=np.asarray(actual),qpaths=np.asarray(actual_q),case0_frames=selected_frames)
def main():
 if sys.argv[1]=='generate':generate()
if __name__=='__main__':main()
