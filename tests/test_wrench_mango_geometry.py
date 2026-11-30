from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from wrench_mango_geometry import MangoWrenchGeometry, convex_ellipsoid_separation, opposition_metrics


class MangoWrenchGeometryTests(unittest.TestCase):
    def test_palm_clearance_certifies_disjoint_geometry_and_rejects_overlap(self):
        vertices = np.array([[x, y, z] for x in (-.018, .018)
                             for y in (-.013, .013) for z in (.047, .055)])
        direction = np.eye(3)
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        axes = np.array([.045, .027, .035])
        clearance = convex_ellipsoid_separation(vertices, np.zeros(3), rotation, axes, direction)
        self.assertAlmostEqual(clearance, .012)
        self.assertLess(convex_ellipsoid_separation(vertices, [0., 0., .017], rotation, axes, direction), 0.)


    def test_opposition_rewards_aligned_contacts_with_span_along_the_fruit(self):
        points = np.array([[0., -.03, 0.], [-.02, .03, 0.], [.02, .03, 0.]])
        normals = np.array([[0., 1., 0.], [0., -1., 0.], [0., -1., 0.]])

        def contact(i, normal):
            return {"digit": ("thumb", "ring", "pinky")[i], "reachable_on_proxy": True,
                    "xyz_m": points[i], "inward_normal": normal}

        opposed = opposition_metrics([contact(i, normal) for i, normal in enumerate(normals)], [1., 0.])
        parallel = opposition_metrics([contact(i, normals[0]) for i in range(3)], [1., 0.])
        self.assertEqual(opposed["aligned_opposing_count"], 2)
        self.assertAlmostEqual(opposed["long_axis_opposing_span_m"], .04)
        self.assertEqual(parallel["aligned_opposing_count"], 0)
        self.assertEqual(parallel["long_axis_opposing_span_m"], 0.)

    def test_runtime_replaces_zero_only_with_a_certificate_above_guard_floor(self):
        class NativeDistance:
            def runtime_palm_gap(self):
                return 0.

        class Guard(MangoWrenchGeometry, NativeDistance):
            cfg = {"min_runtime_palm_clearance_m": .006}
            state = "PRESHAPE_AND_CLOSE"
            geometry_palm_corrections = 0
            geometry_lowest_recovered_gap_m = None

            def certified_palm_gap(self):
                return self.clearance

        guard = Guard()
        guard.clearance = .003
        self.assertEqual(guard.runtime_palm_gap(), 0.)
        guard.clearance = .011
        self.assertEqual(guard.runtime_palm_gap(), .011)
        self.assertEqual(guard.geometry_palm_corrections, 1)
        guard.state = "LIFT"
        self.assertEqual(guard.runtime_palm_gap(), 0.)

    def test_fallback_is_limited_to_standby(self):
        guard = MangoWrenchGeometry()
        guard.geometry_replans = 0
        options = [(name, np.zeros(3), [0., 0., 0.], 0.)
                   for name in ("calibrated_prior", "raised_opposition", "center_low_yaw")]
        guard.state = "LIFT"
        self.assertEqual(guard.wrench_replan_variants(options), [])
        self.assertEqual(guard.geometry_replans, 0)
        guard.state = "TARGET_SELECT"
        self.assertEqual(len(guard.wrench_replan_variants(options)), 3)
        self.assertEqual(guard.geometry_replans, 1)
