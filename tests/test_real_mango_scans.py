import unittest

import numpy as np
import trimesh

from fruit_sorting.simulation.real_mango_scans import collision_shapes, hull_mesh, normalize, surface_gap


class RealScanGeometryTest(unittest.TestCase):
    def test_uniform_scale_preserves_all_interpoint_ratios(self):
        source = trimesh.creation.box(extents=[2, 1, 0.6])
        transformed, conversion = normalize(source, 0.12)
        left = np.linalg.norm(source.vertices[:, None] - source.vertices, axis=-1)
        right = np.linalg.norm(transformed.vertices[:, None] - transformed.vertices, axis=-1)
        np.testing.assert_allclose(right, left * conversion["uniform_scale_m_per_source_unit"])
        self.assertAlmostEqual(max(transformed.extents), 0.12)

    def test_hull_gap_resolves_a_concavity(self):
        mesh = trimesh.creation.box()
        hull = hull_mesh(mesh)
        results = surface_gap(hull, np.array([[0, .5, 0], [0, .498, 0]]))
        np.testing.assert_allclose(results, [0., 2.], atol=1e-8)


    def test_sectioned_box_volume_and_outer_surface(self):
        source = trimesh.creation.box(extents=[2, 1, 0.6])
        parts, exterior = collision_shapes(source, 3)
        self.assertEqual(len(parts), 3)
        self.assertAlmostEqual(sum(part.volume for part in parts), source.volume)
        self.assertAlmostEqual(exterior.area, source.area)
