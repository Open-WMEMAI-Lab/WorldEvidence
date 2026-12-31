"""Test episode indexing."""
import unittest
import numpy as np
from worldevidence.trifinger_episodes import episode_bounds, window_steps


class EpisodeTests(unittest.TestCase):
    def test_variable_lengths_and_tail(self):
        flags = np.zeros(1502, dtype=bool)
        flags[[748, 1499]] = True
        starts, ends, audit = episode_bounds(flags, len(flags), np.array([748, 1499]))
        np.testing.assert_array_equal(starts, [0, 749])
        np.testing.assert_array_equal(ends, [748, 1499])
        self.assertEqual(audit["length_histogram"], {"749": 1, "751": 1})
        self.assertEqual(audit["unmarked_tail_rows"], 2)
        for lo, hi in zip(starts, ends):
            t = window_steps(hi-lo+1)
            self.assertTrue(np.all(lo+t-8 >= lo))
            self.assertTrue(np.all(lo+t+16 <= hi))

    def test_fixed_length_and_exclusive_metadata(self):
        flags = np.zeros(1500, dtype=bool)
        flags[[749, 1499]] = True
        _, _, audit = episode_bounds(flags, len(flags), np.array([750, 1500]))
        self.assertEqual(audit["publisher_ends"], "matches exclusive timeout endpoints")
        np.testing.assert_array_equal(window_steps(750), np.arange(8, 734, 24))

    def test_invalid_flags_and_conflicting_metadata(self):
        for flags in (np.zeros(2), np.array([0, 2]), np.zeros((1, 2))):
            with self.assertRaises(ValueError):
                episode_bounds(flags, 2)
        with self.assertRaises(ValueError):
            episode_bounds([0, 1, 0, 1], 4, np.array([0, 3]))

    def test_short_episode(self):
        self.assertEqual(len(window_steps(24)), 0)
        self.assertEqual(len(window_steps(192)), 7)
        self.assertEqual(len(window_steps(193)), 8)


if __name__ == "__main__":
    unittest.main()
