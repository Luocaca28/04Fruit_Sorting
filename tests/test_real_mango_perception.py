import unittest

import numpy as np

from fruit_sorting.perception.mango_rgbd import classify_route, measure
from fruit_sorting.perception.rgbd import Camera


class SingleMangoPerceptionTest(unittest.TestCase):
    def test_blank_table_requires_review(self):
        rotation = np.diag([1., -1., -1.])
        camera = Camera(100, 100, 100., rotation, np.array([0., 0., 1.]))
        rgb = np.ones((100, 100, 3), dtype=np.uint8) * 140
        depth = np.full((100, 100), 1., dtype=float)
        result, _ = measure(rgb, depth, camera, 0., [-.4, .4, -.4, .4])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(classify_route(result, [.102, .121], .004)["bin"], "review")

    def test_visual_route_uses_uncertainty_and_marker(self):
        evidence = dict(status="ok", long_axis_m=.092, uncertainty_m=.003,
                        appearance="no_obvious_test_marker")
        self.assertEqual(classify_route(evidence, [.102, .121], .004)["bin"], "small")
        self.assertEqual(classify_route({**evidence, "long_axis_m": .104}, [.102, .121], .004)["bin"], "review")
        self.assertEqual(classify_route({**evidence, "appearance": "synthetic_defect"}, [.102, .121], .004)["bin"], "reject")

    def test_both_axes_derived_from_metric_depth(self):
        w = h = 160
        camera = Camera(w, h, 200., np.diag([1., -1., -1.]), np.array([0., 0., .7]))
        rgb = np.zeros((h, w, 3), np.uint8)
        depth = np.full((h, w), .7)
        v, u = np.indices(depth.shape)
        mask = ((u-85)/18)**2 + ((v-70)/12)**2 <= 1
        depth[mask] = .65
        rgb[mask] = [140, 185, 52]
        result, mask = measure(rgb, depth, camera, 0., [-.2,.2,-.2,.2])
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["long_axis_m"], .117, delta=.005)
        self.assertAlmostEqual(result["short_axis_m"], .078, delta=.005)
        self.assertGreater(int(mask.sum()), 600)
