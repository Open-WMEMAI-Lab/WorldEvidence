import unittest
import numpy as np
from worldevidence.physical_four_metrics import midrank,result,transfer,truth,TIMES,SCHEDULES
from worldevidence.physical_four_data import grid,deltas,pose_for,N

class FourPhysicalTests(unittest.TestCase):
    def test_clock(self):
        for fps in (3,5,30):
            t=np.arange(8*fps+1)/fps
            ix=grid(t,fps)
            self.assertEqual(len(set(ix)),N)
            self.assertLessEqual(max(abs(t[ix]-np.arange(N)/3)),.5/fps+1e-4)
        with self.assertRaises(RuntimeError):grid(np.arange(5)/3,3)
    def test_rotation_wrap(self):
        p=np.zeros((2,7));p[:,5]=[np.pi-.01,-np.pi+.01]
        self.assertAlmostEqual(float(deltas(p)[0,5]),.02,places=5)
    def test_state_mapping(self):
        x=np.zeros((2,8));x[:,7]=[.2,.8]
        np.testing.assert_allclose(pose_for("bridge",x)[:,6],[.8,.2])
        x[:,6]=1
        np.testing.assert_allclose(pose_for("rt1",x)[:,6],[.2,.8])
        with self.assertRaises(RuntimeError):pose_for("bridge",x)
    def test_rank_and_equal_budget(self):
        self.assertEqual([len(SCHEDULES[a]) for a in ("early","late","uniform")],[4,4,4])
        t=np.arange(8,dtype=float);x=np.tile(t[:,None],(1,len(TIMES)))
        r=result(x,t,t)
        self.assertEqual(r["early"]["rank_regret"],0)
        self.assertAlmostEqual(r["random"]["rank_regret"],.5)
        perm=[5,1,3,7,2,0,6,4]
        q=result(x[perm],t[perm],t[perm])
        self.assertEqual(q["early"]["rank_regret"],r["early"]["rank_regret"])
        z=result(np.zeros_like(x),t,t)
        self.assertAlmostEqual(z["early"]["rank_regret"],.5)
    def test_integer_tie_permutation(self):
        rng=np.random.default_rng(32)
        for _ in range(100):
            x=rng.integers(0,4,(8,len(TIMES)))
            t=rng.integers(0,4,8).astype(float);a=rng.integers(0,4,8).astype(float)
            q=result(x,t,a);p=rng.permutation(8);z=result(x[p],t[p],a[p])
            for k in q:
                self.assertEqual(set(q[k]["indices"]),set(p[z[k]["indices"]]))
                self.assertAlmostEqual(q[k]["rank_regret"],z[k]["rank_regret"])
    def test_source_selection(self):
        rows=[{a:{"rank_regret":v} for a,v in zip(("early","late","uniform"),(.1,.3,.2))}]
        target=[{a:{"rank_regret":v} for a,v in zip(("early","late","uniform"),(.6,.3,.2))}]
        q=transfer(rows,target)
        self.assertEqual(q["selected"],"early")
        self.assertAlmostEqual(q["extra_regret"],.4)
    def test_truth(self):
        c=np.zeros((8,18,7));r=np.zeros((18,7))
        c[1,:,0]=1
        a,b=truth(c,r,"droid")
        self.assertEqual(a[0],0);self.assertAlmostEqual(a[1],9.5)
        self.assertEqual(a[1],b[1])
        u=np.zeros((8,19,6));v=np.zeros((19,6));u[:,:,0]=np.arange(19)
        a,b=truth(c,r,"soarm",u,v)
        self.assertTrue(np.isfinite(a).all())
if __name__=="__main__":unittest.main()
