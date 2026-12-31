import unittest
from worldevidence.physical_confirmatory import SHIFTS, aggregate, contrast, required_clusters, design


class ConfirmatoryTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(required_clusters(), 722)
        self.assertEqual(required_clusters(joint=True), 1137)
        self.assertEqual(design()['claims'], 30)
        self.assertGreater(required_clusters(.1), required_clusters(.2))

    def test_bound(self):
        r = contrast([.2] * 722)
        self.assertTrue(r['per_claim_count_gate'])
        self.assertFalse(r['joint_count_gate'])
        self.assertTrue(r['rejects_zero_conditional'])
        self.assertEqual(contrast([-.2] * 1137)['adjusted_p'], 1.)
        self.assertTrue(contrast([0.] * 1137)['joint_count_gate'])
        self.assertFalse(contrast([0.] * 1137)['rejects_zero_conditional'])

    def test_cluster_not_shift_count(self):
        rows = {e: {s: v for s in SHIFTS} for e, v in [('a', .2), ('b', .4), ('c', -.1)]}
        q = aggregate(rows, {'a': 'session1', 'b': 'session1', 'c': 'session2'})
        self.assertEqual(len(q), 2)
        self.assertAlmostEqual(q['session1'], .3)
        self.assertAlmostEqual(contrast(q.values())['mean'], .1)

    def test_reject_incomplete_or_invalid(self):
        with self.assertRaises(ValueError): aggregate({'a': {'dim': .2}}, {'a': 's'})
        with self.assertRaises(ValueError): aggregate({'a': {s: .2 for s in SHIFTS}}, {})
        with self.assertRaises(ValueError): contrast([float('nan')])
        with self.assertRaises(ValueError): contrast([1.1])


if __name__ == '__main__':
    unittest.main()
