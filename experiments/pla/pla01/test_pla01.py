"""Independent checks using unittest and NumPy."""
import unittest
import numpy as np
from pla01 import make_contexts, physical_transition, observe, predict, target, population_fit, losses, G

class TestPhysics(unittest.TestCase):
    def test_analytic_matches_independent_rk4(self):
        # Independent integration of Newton's second law in original units.
        for domain in ("sliding_coulomb","spring_mass"):
            c=make_contexts(domain,12,123)
            for dt in (.2,.4):
                u=np.array([-2.25,0.,2.25])
                x,v=physical_transition(c,u,dt)
                mass=1/c["beta"][:,:,None]
                f0=c["f0"][:,None,None]
                F=f0+u[None,None,:]
                x0=c["x0"][:,None,None]; v0=c["v0"][:,None,None]
                mu=(f0/mass-c["a0"][:,None,None])/G
                k=mass*c["omega"][:,:,None]**2
                def derivative(s):
                    xx,vv=s
                    force=F-mu*mass*G*np.sign(vv) if domain=="sliding_coulomb" else F-f0-k*(xx-x0)
                    return np.stack([vv,force/mass])
                state=np.stack([np.broadcast_to(x0,x.shape),np.broadcast_to(v0,v.shape)]).copy()
                h=dt/100
                for _ in range(100):
                    a=derivative(state);b=derivative(state+h*a/2)
                    d=derivative(state+h*b/2);e=derivative(state+h*d)
                    state+=h*(a+2*b+2*d+e)/6
                np.testing.assert_allclose(state[0],x,atol=1e-8,rtol=0)
                np.testing.assert_allclose(state[1],v,atol=1e-8,rtol=0)
    def test_equivalent_raw_histories(self):
        for domain in ("sliding_coulomb","spring_mass"):
            c=make_contexts(domain,64,42)
            for dt in (.2,.4):
                for x in physical_transition(c,np.zeros(8),dt):
                    np.testing.assert_array_equal(x[:,0],x[:,1])
                for x in observe(c,np.zeros(8),dt,.03,.001,np.random.default_rng(21)):
                    np.testing.assert_array_equal(x[:,0],x[:,1])
    def test_closed_form_floor(self):
        for d in ("sliding_coulomb","spring_mass"):
            c=make_contexts(d,64,2);u=np.array([-.75,0.,.75]);y=target(c,u,.2)
            a=y-y[...,1,None]
            mid=a.mean(axis=1,keepdims=True)
            z=mid+np.random.default_rng(123).normal(size=mid.shape)
            for p in (mid,z):
                lhs=((p-a)**2).mean(axis=1)
                rhs=(p[:,0]-mid[:,0])**2+(a[:,0]-a[:,1])**2/4
                np.testing.assert_allclose(lhs,rhs,atol=1e-14)
    def test_evidence_equal_and_query_disjoint(self):
        u=np.tile([-1.5,1.5],4);r=np.zeros_like(u);q=[-2.25,-.75,0,.75,2.25]
        self.assertEqual(len(u),len(r));self.assertEqual(u.sum(),r.sum())
        self.assertFalse(set(u)&set(q))
        # Same total signed applied force; probing does not match absolute offset energy.
        self.assertGreater(np.abs(u).sum(),np.abs(r).sum())
    def test_crossed_preserves_marginals(self):
        c=make_contexts("sliding_coulomb",16,1);u=np.tile([-1.5,1.5],4);y=target(c,u,.2)
        cross=y.reshape(16,2,-1,2)[...,::-1].reshape(y.shape)
        np.testing.assert_array_equal(np.sort(y,axis=-1),np.sort(cross,axis=-1))
        self.assertFalse(np.array_equal(y,cross))
    def test_no_update_invariance_and_oracle(self):
        u=np.tile([-1.5,1.5],4);q=np.array([-2.25,0,2.25]);c=make_contexts("sliding_coulomb",16,1)
        y=target(c,u,.2);truth=target(c,q,.2)
        for method in ("population","mean_residual","ridge_residual","memory_kernel","local_ls"):
            p=predict(method,np.zeros(3),np.zeros(0),u[:0],y[...,:0],q,.25,.75)
            np.testing.assert_array_equal(p,np.zeros_like(truth))
        l=losses(truth,truth,q,.2,np.array([-.1,0,.1]))
        np.testing.assert_array_equal(l["effect_mse"],0)
        np.testing.assert_array_equal(l["regret"],0)
    def test_noiseless_lstsq_recovers_force_effect(self):
        for d in ("sliding_coulomb","spring_mass"):
            c=make_contexts(d,32,1);u=np.tile([-1.5,1.5],4);q=np.array([-2.25,0,2.25])
            y=target(c,u,.2);truth=target(c,q,.2)
            p=predict("local_ls",np.zeros(3),np.zeros(8),u,y,q,.25,.75)
            np.testing.assert_allclose(p,truth,atol=1e-14)
    def test_split_seeds_and_train_only_prior(self):
        c=make_contexts("spring_mass",32,841101)
        d=make_contexts("spring_mass",32,841103)
        self.assertFalse(np.any(np.isin(c["f0"],d["f0"])))
        u=np.array([-2.25,0,2.25]);y=target(c,u,.2)
        p=population_fit(y,u)
        np.testing.assert_allclose(p,population_fit(y.copy(),u),rtol=0,atol=0)
    def test_reordering_hidden_worlds_is_equivariant(self):
        c=make_contexts("spring_mass",16,21)
        swapped={**c,"beta":c["beta"][:,::-1],"omega":c["omega"][:,::-1]}
        for a,b in zip(physical_transition(c,[-2.25,0,2.25],.4),physical_transition(swapped,[-2.25,0,2.25],.4)):
            np.testing.assert_array_equal(a[:,::-1],b)

if __name__=="__main__":
    unittest.main(verbosity=2)
