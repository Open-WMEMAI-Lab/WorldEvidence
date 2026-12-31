"""Publisher Reacher; generated within-episode damping schedules; state-sensor model-based controller."""
import argparse, hashlib, importlib.util, json, os, pathlib, sys, types
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
os.environ.setdefault('MUJOCO_GL','egl')
SWM=ROOT/'compare_runtime/stablewm_min'
sys.path.insert(0,str(SWM))
import stable_worldmodel
ns=types.ModuleType('stable_worldmodel.envs.dmcontrol')
ns.__path__=[str(SWM/'stable_worldmodel/envs/dmcontrol')]
sys.modules[ns.__name__]=ns
from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
import mujoco
P=ROOT/'compare_reacher/old_r/preplay_reacher/upstream/preplaywm/ood_wrappers.py'
sp=importlib.util.spec_from_file_location('author_ood',P);ood=importlib.util.module_from_spec(sp);sp.loader.exec_module(ood)
S=ROOT/'compare_reacher/old_q/preplay_reacher/data/reacher_2c_ood_2x_damping.json'
assert hashlib.sha256(S.read_bytes()).hexdigest()=='23a298c05343cd55a57784c72c36df5bf3e88875eb09feea7e45aaec70b0c799'
TASKS=json.loads(S.read_text())['tasks']
GRID=np.array([.5,.75,1.,1.25,1.5,1.75,2.,2.5,3.])
METHODS=('nominal','full','recent','reset','recurrent','no_probe_evidence')
BUDGET=160
WIN=6
NOM=int(np.where(GRID==1.)[0][0])
SIGMA=.25 # fixed before execution, sensitivity required before general claim
def angle(x): return (x+np.pi)%(2*np.pi)-np.pi
def obs(raw):
 p=raw.env.physics
 return np.r_[p.data.qpos.copy(),p.data.qvel.copy()]
class Shadow:
 def __init__(self):
  self.raw=ReacherDMControlWrapper();self.raw.reset(seed=6026)
  self.p=self.raw.env.physics
  self.base=self.p.model.dof_damping.copy()
  self.n=int(round(self.raw.action_repeat*self.raw.env.control_timestep()/self.p.model.opt.timestep))
  spec=self.raw.env.action_spec()
  assert np.allclose(spec.minimum,-1) and np.allclose(spec.maximum,1)
  # Qualification checks scaled actuator commands in true native wrapper.
 def step(self,x,a,g,steps=1):
  p=self.p;p.model.dof_damping[:]=self.base*g
  p.data.qpos[:]=x[:2];p.data.qvel[:]=x[2:];p.data.qacc_warmstart[:]=0.
  p.data.ctrl[:]=a;p.forward()
  for _ in range(self.raw.action_repeat*steps):
   p.step(self.n//self.raw.action_repeat)
  return np.r_[p.data.qpos.copy(),p.data.qvel.copy()]
 def close(self):self.raw.close()
def setup(t):
 raw=ReacherDMControlWrapper();env=ood.OODReacherWrapper(raw)
 env.reset(seed=6026,options={'state':np.r_[t['start_qpos'],t['start_qvel']]})
 env.configure_ood(damping_mult=1.)
 assert np.array_equal(obs(raw),np.r_[t['start_qpos'],t['start_qvel']])
 return raw,env
def qualify(shadow):
 errors=[]
 for t in TASKS[:2]:
  raw,env=setup(t)
  for g in (1.,2.,1.6):
   env.configure_ood(damping_mult=g);raw.env.physics.forward()
   for a in (np.array([.3,-.4]),np.array([-.7,.2])):
    x=obs(raw);y=shadow.step(x,a,g);env.step(a);e=obs(raw)
    errors.append(float(np.max(np.abs(y-e))))
  env.close()
 assert max(errors)<1e-7, f'Shadow invalid, do not generate results: {errors}'
 return errors
def soft(x):
 q=np.exp(x-x.max());return q/q.sum()
class Memory:
 def __init__(self,method):
  self.method=method;self.records=[];self.bank=[];self.active=[]
 def add(self,l,probe):
  if self.method=='no_probe_evidence' and probe:return
  self.records.append(l)
  if self.method not in ('reset','recurrent','no_probe_evidence'):return
  # Surprise on three successive recent likelihoods under the older estimate.
  if len(self.active)>=6:
   prev=np.sum(self.active[:-3],axis=0)
   new=np.sum(self.active[-3:]+[l],axis=0)
   if new.max()-new[np.argmax(prev)]>4:
    if self.method!='reset':
     self.bank.append(soft(prev))
     self.bank=self.bank[-6:]
    self.active=self.active[-3:]
  self.active.append(l)
 def infer(self):
  if self.method=='nominal' or not self.records:return float(GRID[NOM])
  r=self.records
  if self.method=='recent':r=r[-WIN:]
  if self.method in ('reset','recurrent','no_probe_evidence'):r=self.active[-30:]
  score=np.sum(r,axis=0)
  if self.method in ('recurrent','no_probe_evidence') and self.bank:
   # Reuse a stored regime only if its average evidence odds outweigh uniform.
   witness=np.sum(r[-WIN:],axis=0);w=soft(witness)
   prior=max(self.bank,key=lambda p:float(p@w))
   if float(prior@w)>2/len(GRID):
    score+=np.log(.25/len(GRID)+.75*prior)
  return float(GRID@soft(score))
def controller(shadow,x,goal,g):
 # All methods use precisely the same 25-action proposal set and 3-step rollout budget.
 candidates=np.array([(a,b) for a in (-1.,-.5,0.,.5,1.) for b in (-1.,-.5,0.,.5,1.)])
 err=angle(goal-x[:2])
 scores=[]
 for a in candidates:
  y=shadow.step(x,a,g,steps=3)
  scores.append(np.sum(angle(goal-y[:2])**2)+.007*np.sum(y[2:]**2)+.0005*np.sum(a*a))
 return candidates[int(np.argmin(scores))]
def schedule(case,kind):
 # Generated schedules, not the publisher's own OOD protocol. Fixed before execution.
 rng=np.random.default_rng(261226+case)
 a,b=(1.,float(TASKS[case]['damping_mult'])) if kind=='publisher_values' else (1.1,2.2)
 if kind=='static':a=b=1.
 if kind=='reverse':a,b=2.2,1.1
 # No schedule or phase ID enters method or controller.
 t1=int(rng.integers(42,59));t2=int(rng.integers(98,119))
 return np.r_[np.full(t1,a),np.full(t2-t1,b),np.full(BUDGET-t2,a)],(t1,t2)
def run(shadow,case,kind,method,replay=None):
 t=TASKS[case];raw,env=setup(t)
 true,sw=schedule(case,kind);mem=Memory(method);goal=np.asarray(t['goal_qpos'])
 x=obs(raw);path=[x];acts=[];ests=[];logs=[]
 probes=np.random.default_rng(35000+case).choice([-0.7,0.7],(BUDGET,2))
 for i in range(BUDGET):
  if i==0 or true[i]!=true[i-1]:
   env.configure_ood(damping_mult=float(true[i]));raw.env.physics.forward() # evaluator only; refresh cached dynamics after hidden change
  probe=i%16==4
  g=mem.infer()
  a=probes[i] if probe else controller(shadow,x,goal,g)
  if replay is not None: a=replay[i]
  predictions=np.stack([shadow.step(x,a,z) for z in GRID])
  env.step(np.asarray(a,np.float64));y=obs(raw)
  dif=predictions-y;dif[:,:2]=angle(dif[:,:2])
  ll=-.5*np.sum(dif[:,2:]**2,axis=1)/SIGMA**2-.5*np.sum(dif[:,:2]**2,axis=1)/(.02**2)
  mem.add(ll,probe)
  acts.append(a.copy());ests.append(g);logs.append(ll);path.append(y);x=y
 env.close()
 return dict(path=np.asarray(path),actions=np.asarray(acts),estimated_damping=np.asarray(ests),log_likelihood=np.asarray(logs),true_damping=true,switches=np.array(sw),goal=goal)
def replay_case(case,kind,actions):
 # Independent physical replay: never instantiate policy or shadow model.
 t=TASKS[case];raw,env=setup(t);true,_=schedule(case,kind);path=[obs(raw)]
 for i,a in enumerate(actions):
  if i==0 or true[i]!=true[i-1]:
   env.configure_ood(damping_mult=float(true[i]));raw.env.physics.forward()
  env.step(np.asarray(a,np.float64));path.append(obs(raw))
 env.close()
 return np.asarray(path)
def metrics(d):
 e=np.linalg.norm(angle(d['path'][:,:2]-d['goal']),axis=-1)
 # Fixed terminal + sustained thresholds; recovery means return after recurrence.
 t1,t2=d['switches']; h=np.flatnonzero(e[t2+1:]<=.15)
 return dict(terminal=float(e[-1]),success=int(e[-1]<=.15),sustained=int(np.max(e[-10:])<=.15),recovery=int(h[0]+1) if len(h) else BUDGET-int(t2)+1,recurrence_mean_error=float(e[t2+1:].mean()),controller_action_effort=float(np.sum(d['actions']**2)),damping_mae=float(np.abs(d['estimated_damping']-d['true_damping']).mean()))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default='results');ap.add_argument('--start',type=int,default=2);ap.add_argument('--stop',type=int,default=50);args=ap.parse_args()
 assert 2<=args.start<args.stop<=50
 out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True);shadow=Shadow();q=qualify(shadow)
 rows=[]
 for case in range(args.start,args.stop):
  for kind in ('publisher_values','unseen_values','reverse','static'):
   for method in METHODS:
    d=run(shadow,case,kind,method)
    repeat=replay_case(case,kind,d['actions'])
    # Full native fresh-reset replay must reproduce path; no silent tolerance.
    assert np.array_equal(d['path'],repeat), (case,kind,method)
    f=out/f'{case:02d}-{kind}-{method}.npz';np.savez_compressed(f,**d)
    rows.append(dict(case=case,schedule=kind,method=method,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),**metrics(d)))
    (out/'partial.json').write_text(json.dumps({'status':'partial','qualification_max_abs':max(q),'rows':rows},indent=2))
    print(rows[-1],flush=True)
  # checkpoint per source case
 shadow.close()
 (out/'complete.json').write_text(json.dumps({'status':'complete requested range','cases':[args.start,args.stop],'qualification_max_abs':max(q),'mujoco':mujoco.__version__,'numpy':np.__version__,'rows':rows},indent=2))
if __name__=='__main__':main()
