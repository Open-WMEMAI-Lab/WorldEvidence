import numpy as np
from worldevidence.oracle import evaluate, model_values, partition
from worldevidence.protocol import utilities, control

def test_ambiguous_then_identified():
    # Unit test for the mathematical scoring rule.
    q=np.array([[[0],[0]],[[0],[1]]],dtype=np.int32)
    a=np.zeros((2,1,1))
    u=np.array([[[1.,1.],[0.,0.]],[[0.,1.],[1.,0.]]])
    e0=evaluate(q,a,u,0)
    e1=evaluate(q,a,u,1)
    np.testing.assert_allclose(e0["bayes"],[.5,1.])
    np.testing.assert_allclose(e0["evidence_deficit"],[.5,0.])
    np.testing.assert_allclose(e1["bayes"],[1.,1.])
    np.testing.assert_allclose(model_values(u,e1["choice"]),e1["bayes"])
    assert len(partition(q,a,0))==1 and len(partition(q,a,1))==2

def test_action_history_counts_as_evidence():
    q=np.zeros((2,2,1),dtype=np.int32)
    a=np.array([[[0.]],[[1.]]])
    assert len(partition(q,a,1))==2

def test_fallen_object_zero_utility():
    u,s=utilities(np.array([[0.,0.,.1]]),np.array([[0.,0.]]))
    assert u.item()==0 and not s.item()

def test_controller_is_bounded_and_finite():
    q=np.array([650,375,250,660,375,212],dtype=np.int32)
    for t in range(48):
        a=control("x_long",t,q,q)
        assert a.shape==(4,) and np.max(np.abs(a))<=1 and np.isfinite(a).all()
