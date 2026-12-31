"""Evaluate official TwoRoom checkpoint using common Preplay source branches."""
import argparse, pathlib, json, hashlib, numpy as np, torch,sys
from model_score import load, transform, normalize, scores,R
@torch.inference_mode()
def history_scores(m,history,goal,probes,bank,global_branch=False):
 B,S=bank.shape[:2];H=history.shape[1];m.plan_with_global=global_branch
 a=normalize(np.concatenate([np.broadcast_to(probes[None,None],(B,S,*probes.shape)),bank],axis=2))
 p=transform(history.reshape(-1,*history.shape[-3:])).reshape(B,H,3,192,192)[:,None].expand(B,S,H,3,192,192)
 g=transform(goal)[:,None,None].expand(B,S,1,3,192,192)
 c=m.get_cost(dict(pixels=p,goal=g,action=a),a)
 assert c.shape==(B,S) and torch.isfinite(c).all()
 return c.numpy()
@torch.inference_mode()
def global_gain(m,history,goal,probes,bank):
 # Strict causal calibration: predict the observed probe responses, never
 # future candidate outcomes. Padding is used only for earlier missing frames.
 B,S=bank.shape[:2];assert B==1
 H=history.shape[1];assert H==3
 pix=transform(history.reshape(-1,*history.shape[-3:])).reshape(B,H,3,192,192)
 z=m.encode(dict(pixels=pix))['emb']
 zg=m.encode(dict(pixels=transform(goal)[:,None]))['emb'][:,0]
 p0=normalize(np.stack([np.zeros_like(probes[0]),np.zeros_like(probes[0]),probes[0]])[None])
 p1=normalize(np.stack([np.zeros_like(probes[0]),probes[0],probes[1]])[None])
 pred0=m.predict_global(z[:,[0,0,0]],m.action_encoder(p0))[:,-1]-z[:,0]
 pred1=m.predict_global(z[:,[0,0,1]],m.action_encoder(p1))[:,-1]-z[:,1]
 phat=torch.stack([pred0,pred1],dim=1);obs=z[:,1:]-z[:,:-1]
 alpha=((phat*obs).sum()/(phat.square().sum()+1e-8)).clamp(.25,1.5)
 # Same initial 3 observed frames and complete action history as native rollout.
 acts=normalize(np.concatenate([np.broadcast_to(probes[None,None],(B,S,*probes.shape)),bank],axis=2)).reshape(S,-1,10)
 starts=z.expand(S,-1,-1).clone()
 def run(gain):
  state=starts.clone()
  for k in range(bank.shape[2]):
   prec=m.predict_global(state[:,-H:],m.action_encoder(acts[:,k:k+H]))[:,-1:]
   state=torch.cat([state,state[:,-1:]+gain*(prec-state[:,-1:])],dim=1)
  return (state[:,-1]-zg).square().sum(-1).numpy()
 return run(alpha),run(1.),float(alpha),obs.numpy(),phat.numpy()

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('input');args=ap.parse_args();f=np.load(args.input);ids=f['ids'];h=f['pixels'];goal=f['goals'];probes=f['probes'];a=f['bank'];err=f['errors']
 assert list(ids)==list(range(8)) and h.shape==(8,3,224,224,3) and goal.shape==(8,224,224,3) and probes.shape==(2,5,2) and a.shape==(8,25,5,5,2) and err.shape==(8,25)
 assert np.all(np.isfinite(err)) and np.all(np.isfinite(a))
 m=load();out={};gains=[];observed=[];predicted=[];base_check=[]
 for i in range(len(ids)):
  for mode in ['slot_latest','global_latest','slot_history','global_history']:
   glob='global' in mode
   c=scores(m,h[i:i+1,-1],goal[i:i+1],a[i:i+1],glob) if 'latest' in mode else history_scores(m,h[i:i+1],goal[i:i+1],probes,a[i:i+1],glob)
   out.setdefault(mode,[]).append(c[0])
  c,base,alpha,obs,phat=global_gain(m,h[i:i+1],goal[i:i+1],probes,a[i:i+1])
  native=out['global_history'][-1]
  assert np.allclose(native,base,rtol=2e-5,atol=1e-5),float(np.max(np.abs(native-base)))
  out.setdefault('global_gain',[]).append(c);gains.append(alpha);observed.append(obs[0]);predicted.append(phat[0]);base_check.append(float(np.max(np.abs(native-base))))
  print('context',int(ids[i]),'native costs complete; causal alpha',alpha,flush=True)
 out={k:np.stack(v) for k,v in out.items()}
 score_summary={}
 for name,c in out.items():
  ix=c.argmin(axis=1);e=err[np.arange(len(ids)),ix];reg=e-err.min(axis=1)
  score_summary[name]=dict(selected=ix.tolist(),errors=e.tolist(),regret=reg.tolist(),mean_error=float(e.mean()),mean_regret=float(reg.mean()),oracle_hits=int((reg<1e-6).sum()))
 np.savez_compressed(R/'scores.npz',ids=ids,errors=err,alpha=np.asarray(gains),observed_displacement=np.asarray(observed),predicted_displacement=np.asarray(predicted),base_check=np.asarray(base_check),**out)
 (R/'scores.json').write_text(json.dumps({'source_sha256':sha(args.input),'metrics':score_summary,'alpha':gains,'alpha_one_native_max_difference':max(base_check)},indent=2))
 print(score_summary,flush=True)
if __name__=='__main__':main()
