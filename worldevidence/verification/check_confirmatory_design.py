import itertools
import math
import unittest
from worldevidence.confirmatory_design import (finite_memory_oracle,power_bound,critical_mean,zero_shortcut_upper,shortcut_sample_size)

class ConfirmatoryTests(unittest.TestCase):
    def test_exhaustive_oracle(self):
        for values in itertools.product((0,1),repeat=6):
            t=[values[i:i+2] for i in range(0,6,2)]
            q=finite_memory_oracle(t)
            # Independent enumeration of every deterministic world-aware selector.
            aware=max(sum(t[r][j] for j,r in enumerate(selection))/2
                      for selection in itertools.product(range(3),repeat=2))
            blind=max(sum(t[r][j] for j in range(2))/2 for r in range(3))
            self.assertEqual(q['informed_ceiling'],aware)
            self.assertEqual(q['blind_ceiling'],blind)
            self.assertEqual(q['information_gap'],aware-blind)
            self.assertEqual(q['necessary_for_perfect_menu_success'],aware==1 and blind<1)
    def test_unreachable_is_not_memory_necessity(self):
        self.assertFalse(finite_memory_oracle([[1,0],[0,0]])['necessary_for_perfect_menu_success'])
    def test_invalid_tables(self):
        for t in ([],[[]],[[0,1],[1]],[[.5,1]]):
            with self.assertRaises(ValueError):finite_memory_oracle(t)
    def test_power_guarantee(self):
        for d in (.05,.1,.2,.3):
            n=power_bound(d);c=critical_mean(n)
            self.assertGreater(d,c)
            self.assertLessEqual(math.exp(-n*(d-c)**2/2),.2)
            self.assertLessEqual(30*math.exp(-n*c*c/2),.05+1e-14)
    def test_exact_shortcut_bound(self):
        for e in (.01,.025,.05,.1):
            n=shortcut_sample_size(e)
            self.assertLessEqual(zero_shortcut_upper(n),e)
            self.assertGreater(zero_shortcut_upper(n-1),e)
            self.assertAlmostEqual((1-zero_shortcut_upper(n))**n,.05/30)

if __name__=="__main__":unittest.main()
