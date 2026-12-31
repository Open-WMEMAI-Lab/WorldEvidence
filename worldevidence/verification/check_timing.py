import unittest
from worldevidence import timing_metrics as m

class TimingTests(unittest.TestCase):
    def test_equal_complete_block_budget(self):
        for k in range(4):
            for a in m.TIMINGS[1:]:
                self.assertEqual(sum(m.refresh(t,a) for t in range(1+k*m.BLOCK,1+(k+1)*m.BLOCK)),m.BUDGET)
    def test_causal_indices(self):
        for a in m.TIMINGS:
            z=m.indices(121,a)
            self.assertEqual(z[0],0)
            for t,j in enumerate(z):
                self.assertLessEqual(j,t)
                self.assertTrue(m.refresh(j,a))
                self.assertEqual(j,max(k for k in range(t+1) if m.refresh(k,a)))
    def test_null_contrast(self):
        q=m.contrasts(dict.fromkeys(m.ARMS,True))
        self.assertEqual(q["early_late_shift_interaction"],0)
        self.assertEqual(q["nominal_success_break"],0)
    def test_interaction(self):
        y=dict.fromkeys(m.ARMS,False)
        y["AB","early"]=y["BA","early"]=True
        self.assertEqual(m.contrasts(y)["early_late_shift_interaction"],1)
        y["CC","early"]=True
        self.assertEqual(m.contrasts(y)["early_late_shift_interaction"],0)
    def test_missing_arm(self):
        with self.assertRaises(ValueError):m.contrasts({})
if __name__=="__main__":unittest.main()
