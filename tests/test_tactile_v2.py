import unittest

import numpy as np

from fruit_sorting.control.tactile_v2 import geometry_fraction, ramp_targets, support_confirmed


class TactileV2Test(unittest.TestCase):
    def test_clearance_reserve_varies_with_observed_aspect_ratio(self):
        self.assertEqual(geometry_fraction((.035, .035, .035), .065), 0.)
        self.assertAlmostEqual(geometry_fraction((.036, .034, .03483), .065), .5)
        self.assertEqual(geometry_fraction((.035, .035, .028), .065), 1.)

    def test_target_ramp_starts_at_preload_and_reaches_nominal(self):
        goal = np.array([1.5, .65])
        np.testing.assert_allclose(ramp_targets(goal, .35, 0., .8), [.35, .35])
        np.testing.assert_allclose(ramp_targets(goal, .35, .8, .8), goal)
        mid = ramp_targets(goal, .35, .4, .8)
        self.assertTrue(np.all(mid > .35) and np.all(mid < goal))

    def test_table_unloaded_and_opposed_upward_load_are_both_required(self):
        force = np.array([[.2, -.8, .4], [0., .7, .5], [0., .1, .4]])
        cfg = dict(max_table_weight_fraction=.12, min_hand_weight_fraction=.78,
                   min_opposition_cosine=.55, min_opposed_force_n=.2)
        self.assertTrue(support_confirmed(force, .02, 1.27, cfg))
        self.assertFalse(support_confirmed(force, float("nan"), 1.27, cfg))
        self.assertFalse(support_confirmed(force, 1.20, 1.27, cfg))
        force[:, 1] = abs(force[:, 1])
        self.assertFalse(support_confirmed(force, .02, 1.27, cfg))
        force.fill(0.)
        self.assertFalse(support_confirmed(force, .02, 1.27, cfg))
