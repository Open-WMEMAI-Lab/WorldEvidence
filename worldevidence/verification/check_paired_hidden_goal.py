import unittest

from worldevidence.paired_hidden_goal import ARMS, summarize


class PairedHiddenGoalTests(unittest.TestCase):
    def setUp(self):
        self.contexts = [dict(pair=0, start=i, layout="original", target=i) for i in (0, 1)]
        self.rows = [dict(context=x, delay=80, arm=a, target=x["target"],
                          first_hit=x["target"] if a in ("visible", "correct") else -1)
                     for x in self.contexts for a in ARMS]

    def test_complete_and_failures_in_denominator(self):
        result = summarize(self.contexts, self.rows)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["contrasts"]["correct_minus_reset"]["difference"], 1.)
        self.assertEqual(result["contrasts"]["correct_minus_visible"]["ties"], 2)

    def test_missing_and_repeated_outcomes_rejected(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                summarize(self.contexts, rows)

    def test_wrong_goal_is_failure_and_opposite_assignment_excluded(self):
        self.rows[1]["first_hit"] = 1
        extra = dict(self.rows[1], target=1, first_hit=1)
        result = summarize(self.contexts, self.rows + [extra])
        self.assertEqual(result["rates"]["correct"], .5)
        self.assertEqual(result["contrasts"]["correct_minus_visible"]["worsened"], 1)


if __name__ == "__main__":
    unittest.main()
