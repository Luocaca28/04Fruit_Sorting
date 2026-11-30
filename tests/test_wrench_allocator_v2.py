import unittest

import numpy as np

from fruit_sorting.control.wrench_allocator import WrenchAllocator
from fruit_sorting.control.grasp_geometry import build_grasp_geometry


class GeometryTests(unittest.TestCase):
    def test_symmetric_support_and_reference_shift(self):
        geometry = build_grasp_geometry([[-.03, 0., 0.], [.03, 0., 0.]],
                                        [[1., 0., 0.], [-1., 0., 0.]], [0, 1], np.zeros(3))
        forces = [[1., 0., .5], [-1., 0., .5]]
        np.testing.assert_allclose(geometry.world_wrench(forces), [0., 0., 1., 0., 0., 0.])
        shifted = build_grasp_geometry(geometry.positions, geometry.normals, [0, 1], [.01, 0., 0.])
        np.testing.assert_allclose(shifted.world_wrench(forces), [0., 0., 1., 0., .01, 0.])
        np.testing.assert_allclose(geometry.matrix @ np.ravel([geometry.bases[i].T @ f for i, f in enumerate(forces)]),
                                   geometry.world_wrench(forces))
        self.assertEqual(geometry.opposition, 1.)

    def test_pure_torque_and_multiple_points_per_finger(self):
        geometry = build_grasp_geometry([[-.02, 0., 0.], [.03, 0., 0.], [.02, .004, 0.]],
                                        [[1., 0., 0.], [-1., 0., 0.], [-1., 0., 0.]], [0, 1, 1], np.zeros(3))
        np.testing.assert_allclose(geometry.world_wrench([[0., 1., 0.], [0., -1., 0.], [0., 0., 0.]]),
                                   [0., 0., 0., 0., 0., -.05])
        self.assertEqual(geometry.normal_map()[1, 3], 1.)
        self.assertEqual(geometry.normal_map()[1, 6], 1.)
        self.assertGreater(geometry.rotation_index(.04), 0.)

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):
            build_grasp_geometry([[0., 0., np.nan]], [[0., 0., 1.]], [0], np.zeros(3))
        with self.assertRaises(ValueError):
            build_grasp_geometry([[0., 0., 0.]], [[0., 0., 0.]], [0], np.zeros(3))


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.geometry = build_grasp_geometry([[-.035, 0., 0.], [.035, 0., 0.]],
                                             [[1., 0., 0.], [-1., 0., 0.]], [0, 1], np.zeros(3))
        self.desired = np.array([0., 0., 1.2, 0., 0., 0.])
        self.controller = WrenchAllocator(effort=.12, peak=1.2, smooth=.03, force_weight=24., torque_weight=8.)

    def solve(self, upper):
        return self.controller.solve(self.geometry, self.desired, [.60, .60], np.zeros(5),
                                     np.asarray(upper), np.array([.8, .8, 0., 0., 0.]), 1.2, .04)

    def test_friction_and_peak_epigraph_produce_balanced_solution(self):
        sol = self.solve([2., 2., 0., 0., 0.])
        self.assertEqual(sol.status, "balanced")
        np.testing.assert_allclose(sol.targets, [1., 1., 0., 0., 0.], atol=1e-6)
        self.assertAlmostEqual(sol.peak, max(sol.targets))
        np.testing.assert_allclose(sol.wrench, self.desired, atol=1e-7)
        self.assertGreaterEqual(sol.minimum_margin_n, -1e-8)

    def test_limited_and_missing_support_are_explicit(self):
        sol = self.solve([.35, .5, 0., 0., 0.])
        self.assertEqual(sol.status, "relaxed")
        self.assertGreater(sol.force_residual_n, .5)
        self.assertTrue(np.all(sol.targets <= np.array([.35, .5, 0., 0., 0.]) + 1e-9))
        empty = build_grasp_geometry([], [], [], np.zeros(3))
        sol = self.controller.solve(empty, self.desired, [], np.zeros(5), np.zeros(5), np.zeros(5), 1.2, .04)
        self.assertEqual(sol.status, "fallback")
        self.assertFalse(sol.balanced)

    def test_epigraph_distributes_peak_when_the_wrench_is_unchanged(self):
        geometry = build_grasp_geometry([[-.035, 0., 0.]] * 2 + [[.035, 0., 0.]] * 2,
                                        [[1., 0., 0.]] * 2 + [[-1., 0., 0.]] * 2,
                                        [0, 1, 2, 3], np.zeros(3))
        inputs = (geometry, self.desired, [.60] * 4, np.zeros(5), [2., 2., 2., 2., 0.],
                  [1., 0., 1., 0., 0.], 1.2, .04)
        without_peak = WrenchAllocator(peak=0., smooth=.2).solve(*inputs)
        with_peak = WrenchAllocator(peak=1.2, smooth=.2).solve(*inputs)
        self.assertTrue(with_peak.balanced and without_peak.balanced)
        self.assertLess(with_peak.peak, without_peak.peak)
        np.testing.assert_allclose(with_peak.wrench, without_peak.wrench, atol=1e-7)
