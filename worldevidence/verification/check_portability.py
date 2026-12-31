import unittest
from worldevidence.portability import ARMS,estimands

class TestPortability(unittest.TestCase):
    def test_all_success(self):
        y={a:True for a in ARMS}
        q=estimands(y)
        self.assertEqual(q["feedback_advantage"],0)
        self.assertEqual(q["finite_trace_information_gap"],0)
        self.assertEqual(q["all_replay_success"],1)
    def test_only_diagonal(self):
        y={a:a[0]=="live" or (a[0]=="replay" and a[1]==a[2]) for a in ARMS}
        q=estimands(y)
        self.assertEqual(q["feedback_advantage"],1)
        self.assertAlmostEqual(q["finite_trace_information_gap"],2/3)
        self.assertEqual(q["nominal_trace_break"],1)
        self.assertEqual(q["all_live_success"],1)
        self.assertEqual(q["instruction_dependence"],1)
    def test_negative_feedback(self):
        y={a:a[0]=="replay" and a[1]!=a[2] for a in ARMS}
        q=estimands(y)
        self.assertEqual(q["feedback_advantage"],-1)
    def test_fail_closed(self):
        y={a:True for a in ARMS}
        y["replay","CC","CC"]=False
        with self.assertRaises(ValueError):estimands(y)
        del y["replay","CC","CC"]
        with self.assertRaises(ValueError):estimands(y)

if __name__=="__main__":unittest.main()
