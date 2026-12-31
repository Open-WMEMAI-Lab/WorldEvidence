import unittest
import numpy as np
from worldevidence.physical_plan_protocol import *


class ProtocolTests(unittest.TestCase):
    def test_disjoint(self):
        ids = [str(i) for i in range(16)]
        a = split(ids)
        self.assertEqual(a, split(ids[::-1]))
        self.assertEqual([len(x) for x in a.values()], [8, 4, 4])
        self.assertEqual(len(set(sum(a.values(), []))), 16)
        with self.assertRaises(ValueError):
            split(['same']*16)

    def test_equal_budget(self):
        for arm in ('early', 'late', 'uniform'):
            self.assertEqual(len(set(SCHEDULES[arm])), 4)
            self.assertEqual(SCHEDULES[arm][-1], HORIZON)
            self.assertTrue(all(t % 3 == 0 for t in SCHEDULES[arm]))

    def test_rank_and_regret(self):
        x = np.tile(np.arange(8.)[:, None], (1, len(TIMES)))
        truth = np.arange(8.)[::-1]
        self.assertEqual(evaluate(x, truth)['early']['regret_m'], 7.)
        self.assertEqual(evaluate(x, truth), evaluate(x**3 + 2, truth))
        self.assertEqual(evaluate(np.zeros_like(x), truth)['uniform']['index'], 0)
        with self.assertRaises(ValueError):
            evaluate(x[:, :-1], truth)

    def test_physical_units(self):
        a = np.zeros((8, HORIZON, 7))
        b = np.zeros((HORIZON, 7))
        a[1, :, 0] = .01
        self.assertAlmostEqual(physical_cost(a, b)[1], .155)
        self.assertEqual(physical_cost(a, b)[0], 0.)

    def test_calibration_only(self):
        x = np.tile(np.arange(8.)[:, None], (1, len(TIMES)))
        a = evaluate(x, np.arange(8.))
        b = evaluate(x, np.arange(8.)[::-1])
        self.assertEqual(transfer([a], [b])['chosen'], 'early')
        self.assertEqual(transfer([a], [b])['extra_regret_m'], 0.)


if __name__ == '__main__':
    unittest.main()
