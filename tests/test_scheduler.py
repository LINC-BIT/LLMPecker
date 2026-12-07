import unittest

import numpy as np

from llmpecker.scheduler import (
    BlockProfiles, BlockUpdate, Window, longest_reliable_period, search,
)


class SchedulerTests(unittest.TestCase):
    def test_period_stops_at_first_unreliable_offset(self):
        self.assertEqual(longest_reliable_period([0.1, 0.2, 0.4, 0.1], 0.2, range(1, 5)), 2)
        self.assertEqual(longest_reliable_period([0.4, 0.1], 0.2, (1, 2)), 0)

    def test_marginal_profile_uses_signed_gain_when_ratio_is_unstable(self):
        blocks = {"a": [{"ratio": [None, 0.5, 1.0], "direct": [-0.05, 0.0, 0.0]}]}
        profiles = BlockProfiles(blocks, {}, {"a": 1.0}, {"a": 1.0}, {"a": 1.0})
        update = profiles.update("a", Window(1, 1), np.array([0.0, 0.0, 0.1, 0.2]))
        np.testing.assert_allclose(update.gain, [0.0, 0.0, -0.05, 0.1])

    def test_common_deployment_and_overlap(self):
        first = BlockUpdate("a", Window(0, 2), 1, 0.4, 4.0, np.array([0.0, 0.0, 0.18, 0.14, 0.14]))
        second = BlockUpdate("b", Window(1, 2), 1, 0.6, 5.0, np.array([0.0, 0.0, 0.0, 0.2, 0.2]))
        profiles = BlockProfiles({}, {("a", "b", 1, 1): [0.03, -0.02]}, {}, {}, {})
        candidates = {"a": [first], "b": [second]}
        old, scaled = np.full(5, 0.7), np.full(5, 0.65)
        latency = np.full(5, 0.1)
        gain, solution = search(candidates, profiles, old, scaled, latency, 9.0, 0.1, 4)
        self.assertEqual(solution, (first, second))
        self.assertAlmostEqual(gain, 0.54)
        self.assertEqual(search(candidates, profiles, old, scaled, latency, 8.0, 0.1, 4)[1], (first,))
        self.assertEqual(search(candidates, profiles, old, scaled, latency, 9.0, 0.09, 4)[1], ())

    def test_no_update_for_negative_gain(self):
        update = BlockUpdate("a", Window(0, 1), 1, 1.0, 1.0, np.array([0.0, -0.2]))
        profiles = BlockProfiles({}, {}, {}, {}, {})
        gains, solution = search({"a": [update]}, profiles, np.ones(2), np.ones(2), np.zeros(2), 1, 1, 1)
        self.assertEqual((gains, solution), (0.0, ()))


if __name__ == "__main__":
    unittest.main()
