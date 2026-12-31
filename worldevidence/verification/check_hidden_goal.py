import itertools
import unittest
from worldevidence import hidden_goal_stats as s

class HiddenGoalTests(unittest.TestCase):
    def test_first_hit(self):
        self.assertEqual(s.score([(0,0),(1,0),(0,1)],0),0)
        self.assertEqual(s.score([(0,1),(1,0)],0),1)
        self.assertEqual(s.score([(1,1)],0),-1)
        self.assertEqual(s.score([(0,0)],1),-1)
    def test_target_blind_bound(self):
        # For every deterministic target-blind first-hit pattern, enumerate
        # all independent assignments. Abstention cannot improve the tail.
        for hits in itertools.product((-1,0,1),repeat=4):
            scores=[sum(a==b for a,b in zip(hits,t)) for t in itertools.product((0,1),repeat=4)]
            for k in range(5):
                self.assertLessEqual(sum(v>=k for v in scores)/16,s.tail(4,k,.5)+1e-12)
    def test_exact_power(self):
        q=s.design()
        self.assertEqual((q["n"],q["critical"]),(151,91))
        self.assertGreaterEqual(q["power"],.90)
        self.assertLessEqual(s.tail(q["n"],q["critical"],.5),q["alpha"])
        for n in range(1,q["n"]):
            self.assertLess(s.tail(n,s.critical(n),.65),.90)
    def test_no_duplicate_context(self):
        with self.assertRaises(ValueError):
            s.report([dict(context=[1],target=0,first_hit=0)]*2)
    def test_all_abstentions(self):
        q=s.report([dict(context=[i],target=i%2,first_hit=-1) for i in range(12)])
        self.assertEqual(q["wins"],0)
        self.assertFalse(q["reject_at_bonferroni"])
if __name__=="__main__":unittest.main()
