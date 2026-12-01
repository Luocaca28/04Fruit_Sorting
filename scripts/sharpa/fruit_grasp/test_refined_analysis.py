"""Numerical diagnostics must use measured joint coordinates."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refined_analysis import finite_differences, aligned_joint_derivatives, xy_stage_motion


class RefinedAnalysisTest(unittest.TestCase):
    def test_actual_joint_trajectory_has_expected_derivatives(self):
        dt = .002
        time = np.arange(10)*dt
        actual_qpos = (.5*3*time**2)[:, None]
        velocity, acceleration, jerk = finite_differences(actual_qpos, dt)
        np.testing.assert_allclose(acceleration, 3., atol=1e-10)
        np.testing.assert_allclose(jerk, 0., atol=1e-7)
        self.assertEqual(len(velocity), 9)

    def test_transport_is_separate_from_grasp_offset(self):
        xy = np.array([[0., 0.], [.001, 0.], [.091, 0.]])
        self.assertAlmostEqual(xy_stage_motion(xy[:2])["max_from_stage_start_mm"], 1.)
        self.assertAlmostEqual(xy_stage_motion(xy[1:])["max_from_stage_start_mm"], 90.)

    def test_aligned_derivatives_mark_early_samples_unavailable(self):
        dt = .002
        t = np.arange(10)*dt
        qpos = (.5*3*t**2)[:, None]
        velocity, acceleration, jerk = aligned_joint_derivatives(qpos, dt)
        self.assertTrue(np.isnan(velocity[0, 0]))
        self.assertTrue(np.isnan(acceleration[:2, 0]).all())
        self.assertTrue(np.isnan(jerk[:3, 0]).all())
        np.testing.assert_allclose(acceleration[2:, 0], 3., atol=1e-10)
        np.testing.assert_allclose(jerk[3:, 0], 0., atol=1e-7)


if __name__ == "__main__":
    unittest.main()
