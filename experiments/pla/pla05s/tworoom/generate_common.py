from source_init import *
import itertools
torch.set_num_threads(1)
ids=np.arange(8);probes=np.broadcast_to(np.array([[0.,-.5],[.5,0.]])[:,None,:],(2,5,2)).astype(np.float32)
tasks,sh=suite();assert sh=='d88e1a0212e1912c53b6fb4659575f45198855edb3bb778fddbca92a08a6d1b1'
env=new_env()
pixels=[];goals=[];banks=[];errs=[];terminal=[];traces=[];frames=[]
for i in ids:
 t=tasks[int(i)];_,g=reset(env,t,False,goal_as_start=True);goals.append(g)
 nine=np.broadcast_to(np.array(list(itertools.product([-1.,0.,1.],repeat=2)))[:,None,None,:],(9,5,5,2))
 varied=np.broadcast_to(np.random.default_rng(251225+int(i)).uniform(-1,1,(16,5,1,2)),(16,5,5,2))
 bank=np.concatenate([nine,varied]).astype(np.float32);banks.append(bank)
 base=None;prefix=None;posall=[];ps=[];fs=[]
 for a,seq in enumerate(bank):
  pos,pic=reset(env,t);pre=[pic];pstates=[pos]
  for block in probes:
   for ctrl in block:p=step(env,ctrl)
   pre.append(render(env));pstates.append(p)
  pre=np.array(pre);pstates=np.array(pstates)
  if prefix is None:prefix=pre;base=pstates
  else:assert np.array_equal(prefix,pre) and np.array_equal(base,pstates)
  trace=[p];snap=[pre[-1]]
  for block in seq:
   for ctrl in block:trace.append(step(env,ctrl))
   if i==0:snap.append(render(env))
  ps.append(trace);posall.append(trace[-1])
  if i==0:fs.append(snap)
 if i==0:frames=np.array(fs)
 pixels.append(prefix);terminal.append(posall);traces.append(ps);err=np.linalg.norm(np.array(posall)-np.array(t['goal']),axis=-1);errs.append(err)
 print('case',i,'min',err.min(),'max',err.max(),flush=True)
np.savez_compressed(R/'shared_branches.npz',ids=ids,pixels=pixels,goals=goals,probes=probes,bank=banks,errors=errs,terminal=terminal,paths=traces,case0_frames=frames)
print('COMPLETE',len(ids)*25,'branches',len(ids)*25*35,'actual environment calls',flush=True)
env.close()
