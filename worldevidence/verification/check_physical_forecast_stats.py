import unittest
from worldevidence.physical_forecast_stats import advantage, summarize


class ForecastStatsTests(unittest.TestCase):
    def row(self, i, a, b):
        return dict(test_index=i, errors={"current":[a]*8,"full":[b]*8})

    def test_bounds(self):
        self.assertEqual(advantage(1,0),1)
        self.assertEqual(advantage(0,1),-1)
        self.assertEqual(advantage(0,0),0)

    def test_matched_denominator(self):
        q=summarize([self.row(0,1,0),self.row(1,0,1)],"current")
        self.assertEqual(q["mean"],0)
        self.assertEqual(q["n"],2)
        self.assertFalse(q["sample_count_gate"])
        self.assertEqual(q["required_independent_episodes"],722)

    def test_reject_invalid(self):
        for rows in ([self.row(0,1,0),self.row(0,1,0)], [self.row(0,-1,0)], [self.row(0,float('nan'),0)]):
            with self.assertRaises(ValueError):
                summarize(rows,"current")


if __name__ == "__main__":
    unittest.main()
