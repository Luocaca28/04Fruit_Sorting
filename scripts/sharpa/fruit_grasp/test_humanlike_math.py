"""Small physical invariants for the V2 optimization controller."""

import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from humanlike_math import contact_wrench, push_reduction, motion_limited, slip_flags


class ContactMathTest(unittest.TestCase):
    def test_wrench_retains_direction_and_moment(self):
        center = np.array([0., 0., 0.])
        contacts = [(np.array([.035, 0., 0.]), np.array([0., 1., 0.])),
                    (np.array([-.035, 0., 0.]), np.array([0., 1., 0.]))]
        force, moment = contact_wrench(center, contacts)
        np.testing.assert_allclose(force, [0., 2., 0.])
        np.testing.assert_allclose(moment, [0., 0., 0.], atol=1e-12)

    def test_reduce_only_finger_pushing_in_displacement_direction(self):
        displacement = np.array([.003, 0.])
        pushing = np.array([.8, 0., 0.])
        opposing = np.array([-.8, 0., 0.])
        self.assertGreater(push_reduction(displacement, pushing, .001, .04), 0.)
        self.assertEqual(push_reduction(displacement, opposing, .001, .04), 0.)

    def test_motion_limit_bounds_speed_and_acceleration(self):
        actual, velocity = motion_limited(np.array([0., 0.]), np.array([2., -2.]),
                                          np.array([0., 0.]), .002,
                                          np.array([.5, .25]), np.array([10., 5.]))
        np.testing.assert_allclose(velocity, [.02, -.01])
        np.testing.assert_allclose(actual, [.00004, -.00002])

    def test_slip_thresholds_are_configurable(self):
        self.assertEqual(slip_flags(.007, .008, .011), (False, False))
        self.assertEqual(slip_flags(.009, .008, .011), (True, False))
        self.assertEqual(slip_flags(.012, .008, .011), (True, True))
        self.assertEqual(slip_flags(.009, .010, .013), (False, False))


if __name__ == "__main__":
    unittest.main()
