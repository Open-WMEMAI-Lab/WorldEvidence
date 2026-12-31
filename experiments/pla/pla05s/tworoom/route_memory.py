"""Evaluate state-feedback navigation on 50 fixed PreplayWM compound cases.
Compare retention of blocked transitions using observed state and goals.
The first-hit threshold is 16 pixels within 100 commands."""
from source_init import *
import heapq,math
torch.set_num_threads(1)
BUDGET=100
MOVES=((1,0),(-1,0),(0,1),(0,-1))
def plan(start,goal,origin,seen,geom):
 left,right,lo,hi,doorlo,doorhi=geom
 def xy(v):return origin[0]+5*v[0],origin[1]+5*v[1]
 def dist(v):
  x,y=xy(v);return math.hypot(x-goal[0],y-goal[1])
 q=[(dist(start)/5,0,start)];prev={start:None};cost={start:0}
 while q:
  _,d,v=heapq.heappop(q)
  if d!=cost[v]:continue
  if dist(v)<16:
   if v==start:return (0,0)
   while prev[v]!=start:v=prev[v]
   return (v[0]-start[0],v[1]-start[1])
  for a in MOVES:
   w=(v[0]+a[0],v[1]+a[1]); x,y=xy(w)
   if (v,w) in seen or not(lo<=x<=hi and lo<=y<=hi):continue
   if left<x<right and not doorlo<=y<=doorhi:continue
   if d+1<cost.get(w,1e10):
    prev[w]=v;cost[w]=d+1;heapq.heappush(q,(d+1+dist(w)/5,d+1,w))
 return (0,0)
def episode(env,t,mode):
 s,img=reset(env,t,mode!='clean'); origin=s.copy(); goal=np.array(t['goal']);base=env.unwrapped
 r=float(base.variation_space['agent']['radius'].value.item());h=base.wall_thickness//2;bs=float(base.BORDER_SIZE);ds=float(base.door_sizes[0])
 geom=(112-h-r,112+h+r,bs+r,224-bs-r,t['door_y']-ds-1.75,t['door_y']+ds+1.75)
 v=(0,0);seen=set();paths=[s];cmd=[];hits=[];frames=[img]
 for k in range(BUDGET):
  a=plan(v,goal,origin,seen,geom) if np.linalg.norm(s-goal)>=16 else (0,0)
  w=(v[0]+a[0],v[1]+a[1]);s2=step(env,a)
  expected=origin+5*np.array(w);blocked=bool(a!=(0,0) and np.linalg.norm(s2-expected)>1e-3)
  if blocked:
   if np.linalg.norm(s2-s)>1e-3:raise RuntimeError(('unexpected nonlattice move',s,s2,expected,geom))
   if mode=='memory':seen.add((v,w))
   elif mode=='one':seen={(v,w)}
  else:
   v=w
   if mode=='one':seen.clear()
  s=s2;paths.append(s);cmd.append(a);hits.append(blocked)
  if (k+1)%20==0:frames.append(render(env))
 return np.array(paths),np.array(cmd),np.array(hits),np.array(frames)
if __name__=='__main__':
 tasks,sh=suite();assert sh=='d88e1a0212e1912c53b6fb4659575f45198855edb3bb778fddbca92a08a6d1b1'
 env=new_env(); modes=['clean','direct','one','memory'];paths=[];commands=[];hits=[];frames=[]
 for mode in modes:
  pp=[];cc=[];hh=[]
  for i,t in enumerate(tasks):
   p,c,h,f=episode(env,t,mode);pp.append(p);cc.append(c);hh.append(h)
   if i==0:frames.append(f)
   if i%10==0:print(mode,i,flush=True)
  paths.append(pp);commands.append(cc);hits.append(hh)
 env.close();np.savez_compressed(R/'route_memory_results.npz',paths=paths,commands=commands,blocked=hits,case0_frames=frames,goals=[t['goal'] for t in tasks],modes=modes,source_sha=sh)
