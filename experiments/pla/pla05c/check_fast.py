import numpy as np, time, physics as p, fast
t=time.time();count=0
for i in range(16):
 m=p.make(p.params(i,['ID','parameter','tether','weak_pad'][i%4],i));d=p.init(m,.01*(i-7));z=p.clone(d);r=np.random.default_rng(i)
 for a in r.integers(0,7,30):
  o=p.macro(m,d,a,True);n=fast.macro(m,z,a,True)
  np.testing.assert_array_equal(o[3],n[3]);np.testing.assert_array_equal(o[:3],n[:3]);count+=1
print('bitwise match',count,'macros; all 10 trace fields and summaries; seconds',time.time()-t)
