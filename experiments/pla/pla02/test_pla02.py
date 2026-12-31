import json,unittest
from pathlib import Path
import numpy as np
from pla02 import generate,actions,physical,measure,stats,gain,limits,fit_prior,update,infer,query_metrics,ci
CFG=json.loads(Path(__file__).with_name("protocol.json").read_text())
D=CFG["domains"]
class TestPLA02(unittest.TestCase):
    def test_independent_world_coordinate_rk4(self):
        # Independently integrate original coupled Newtonian equations in world coordinates.
        for d in D:
            c=generate(d,10,300,CFG);q=c["q"];p=c["a"];u=actions(10,1.)
            force=np.einsum("nki,nji->nkj",u,q)
            matrix=q@ (p[:,:,None]*np.swapaxes(q,1,2))
            np.testing.assert_allclose(matrix,np.swapaxes(matrix,1,2),atol=1e-12)
            self.assertTrue(np.all(np.linalg.eigvalsh(matrix)>0))
            x,v=physical(d,p,u,.4,q)
            def f(z):
                xx,vv=z
                damp_or_spring=xx if d=="coupled_spring" else vv
                return np.stack([vv,force-np.einsum("nij,nkj->nki",matrix,damp_or_spring)])
            z=np.zeros((2,10,4,2));dt=.4/200
            for _ in range(200):
                a=f(z);b=f(z+dt*a/2);cc=f(z+dt*b/2);dd=f(z+dt*cc)
                z+=dt*(a+2*b+2*cc+dd)/6
            np.testing.assert_allclose(z[0],x,atol=1e-9,rtol=0)
            np.testing.assert_allclose(z[1],v,atol=1e-9,rtol=0)
    def test_twin_raw_position_velocity_identity(self):
        for d in D:
            c=generate(d,32,301,CFG)
            u=actions(32,1.,c["probe"])
            for a,b in zip(physical(d,c["a"],u,.4,c["q"]),physical(d,c["c"],u,.4,c["q"])):
                np.testing.assert_array_equal(a,b)
            for a,b in zip(measure(d,c["a"],u,.4,c["q"],c["z"][:,2],.025),measure(d,c["c"],u,.4,c["q"],c["z"][:,2],.025)):
                np.testing.assert_array_equal(a,b)
    def test_nonzero_preserved_and_changed(self):
        for d in D:
            c=generate(d,64,302,CFG);i=np.arange(64);g=gain(d,c["a"],.4);h=gain(d,c["b"],.4)
            np.testing.assert_array_equal(g[i,1-c["changed"]],h[i,1-c["changed"]])
            self.assertTrue(np.all(g[i,1-c["changed"]]>0))
            self.assertTrue(np.all(np.abs(g[i,c["changed"]]-h[i,c["changed"]])>=CFG["min_changed_gain_gap"]))
    def test_equal_budget_and_rank(self):
        u=actions(24,1.);s=actions(24,1.,np.arange(24)%2)
        np.testing.assert_array_equal(u.sum(axis=1),s.sum(axis=1))
        np.testing.assert_array_equal((u*u).sum(axis=(1,2)),(s*s).sum(axis=(1,2)))
        self.assertTrue(np.all(np.linalg.matrix_rank(u)==2))
        self.assertTrue(np.all(np.linalg.matrix_rank(s)==1))
        np.testing.assert_array_equal(np.linalg.norm(u,axis=-1),np.linalg.norm(s,axis=-1))
    def test_gaussian_update_against_numerical_integral(self):
        m,v,s,b=.25,.008,1700.,500.
        mm,vv,_=update(m,v,s,b)
        x=np.linspace(-.5,1.,100001)
        logp=-(x-m)**2/(2*v)-s*x*x/2+b*x;w=np.exp(logp-logp.max());w/=w.sum()
        self.assertAlmostEqual(mm,float((x*w).sum()),places=10)
        self.assertAlmostEqual(vv,float(((x-mm)**2*w).sum()),places=10)
    def test_no_history_is_reset(self):
        n=16;rng=np.random.default_rng(0);s=rng.uniform(0,1000,(n,2));b=.3*s
        for m in ("recent","pooled","joint_memory","component_memory","placebo_component"):
            a=infer(m,np.array([.2,.3]),np.array([.01,.01]),(s,b),[],CFG)
            z=infer("reset",np.array([.2,.3]),np.array([.01,.01]),(s,b),[],CFG)
            for x,y in zip(a,z):np.testing.assert_array_equal(x,y)
    def test_reset_ignores_history(self):
        n=8;s=np.ones((n,2))*100;b=.2*s
        a=infer("reset",np.array([.2,.3]),np.array([.01,.01]),(s,b),[(s,b*100)],CFG)
        z=infer("reset",np.array([.2,.3]),np.array([.01,.01]),(s,b),[],CFG)
        for x,y in zip(a,z):np.testing.assert_array_equal(x,y)
    def test_placebo_derangement(self):
        c=generate(D[0],100,303,CFG);p=c["perm"]
        np.testing.assert_array_equal(np.sort(p),np.arange(100));self.assertTrue(np.all(p!=np.arange(100)))
    def test_ambiguity_floor(self):
        c=generate(D[0],32,304,CFG);a=gain(D[0],c["a"],.4);b=gain(D[0],c["c"],.4)
        pred=(a+b)/2
        qf=CFG["query_force_N"]
        err=(qf*(pred-a))**2/2+(qf*(pred-b))**2/2
        np.testing.assert_allclose(err,(qf*(a-b))**2/4,atol=1e-15)
        pred+=np.random.default_rng(4).normal(size=pred.shape)
        self.assertTrue(np.all((qf*(pred-a))**2/2+(qf*(pred-b))**2/2+1e-15>=(qf*(a-b))**2/4))
    def test_rotation_equivariance_and_oracle(self):
        for d in D:
            c=generate(d,12,305,CFG);u=actions(12,1.)
            _,v=physical(d,c["a"],u,.4,c["q"])
            s,b=stats(u,v,c["q"],.025)
            np.testing.assert_allclose(b/s,gain(d,c["a"],.4),atol=1e-14,rtol=0)
            g=gain(d,c["a"],.4);e,cv,r=query_metrics(g,np.zeros_like(g),g,2.25)
            self.assertTrue(np.all(e==0) and np.all(cv==1) and np.all(r==0))
    def test_split_independence(self):
        a=generate(D[0],32,CFG["seeds"]["dev"],CFG)["a"]
        b=generate(D[0],32,CFG["seeds"]["test"],CFG)["a"]
        self.assertFalse(np.any(np.isin(a,b)))
    def test_unobserved_mixture_prior_and_variance(self):
        n=4;mu=np.array([.2,.3]);var=np.array([.01,.01]);s=np.zeros((n,2));b=np.zeros_like(s)
        for m in ("joint_memory","component_memory"):
            p,v=infer(m,mu,var,(s,b),[(s,b),(s,b)],CFG)
            np.testing.assert_allclose(p,np.broadcast_to(mu,p.shape),atol=1e-14)
            self.assertTrue(np.all(v>=var))
    def test_bootstrap_preserves_context_shape(self):
        r=ci(np.ones((2,32))*3,np.random.default_rng(1),100)
        self.assertEqual(r["n_contexts"],64);self.assertEqual(r["ci95"],[3.,3.])
if __name__=="__main__":unittest.main(verbosity=2)
