import unittest
import numpy as np

from fruit_sorting.perception.rgbd import Camera, detect
from fruit_sorting.planning.grasp_target import vision_target


class RGBDTest(unittest.TestCase):
    def test_optical_transform_and_blank_frame_reject(self):
        camera = Camera(80, 60, 80., np.diag([1., -1., -1.]), np.array([0., 0., 1.]))
        np.testing.assert_allclose(camera.unproject(39.5, 29.5, .25), [0., 0., .75])
        rgb = np.zeros((60, 80, 3), dtype=np.uint8)
        result = detect(rgb, np.full((60, 80), .28), camera, .72)
        self.assertEqual(result["detections"], [])
        with self.assertRaisesRegex(ValueError, "Vision"):
            vision_target(result)
