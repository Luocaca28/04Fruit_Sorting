import unittest

import numpy as np

from fruit_sorting.perception.mango_multitarget import MangoTracker, classify_target, detect_mangoes
from fruit_sorting.perception.rgbd import Camera


class MultiMangoPerceptionTest(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(240, 160, 260., np.diag([1., -1., -1.]), np.array([0., 0., .7]))
        self.rgb = np.full((160, 240, 3), 140, dtype=np.uint8)
        self.depth = np.full((160, 240), .7)
        self.rois = [[-.3, -.07, -.17, .17], [.07, .3, -.17, .17]]

    def add_fruit(self, u, v, radius_u, radius_v, violet=False):
        row, col = np.indices(self.depth.shape)
        mask = ((col-u)/radius_u)**2 + ((row-v)/radius_v)**2 <= 1
        self.depth[mask] = .65
        self.rgb[mask] = [140, 185, 52]
        if violet:
            self.rgb[mask & (abs(col-u) <= 3) & (abs(row-v) <= 3)] = [140, 30, 145]
        return mask

    def detect(self):
        return detect_mangoes(self.rgb, self.depth, self.camera, 0., self.rois)

    def test_blank_table_has_no_targets(self):
        self.assertEqual(self.detect(), ([], []))

    def test_separate_infeed_components_exclude_objects_between_rois(self):
        left = self.add_fruit(53, 79, 19, 13, violet=True)
        right = self.add_fruit(187, 79, 23, 17)
        self.add_fruit(119, 79, 16, 14)

        measurements, masks = self.detect()

        self.assertEqual(len(measurements), 2)
        by_x = sorted(zip(measurements, masks, strict=True), key=lambda item: item[0]["center_world_m"][0])
        for (measurement, mask), expected in zip(by_x, (left, right), strict=True):
            self.assertEqual(mask.dtype, np.dtype(bool))
            np.testing.assert_array_equal(mask, expected)
            self.assertEqual(measurement["status"], "ok")
            self.assertGreater(measurement["quality"], .94)
        self.assertEqual(by_x[0][0]["bbox_xyxy"], [34, 66, 73, 93])
        self.assertEqual(by_x[0][0]["appearance"], "synthetic_defect")
        self.assertAlmostEqual(by_x[0][0]["short_axis_m"], .065, delta=.005)
        self.assertAlmostEqual(by_x[1][0]["short_axis_m"], .085, delta=.005)

    def test_small_artifact_produces_no_detection(self):
        self.add_fruit(53, 79, 8, 6)
        self.assertEqual(self.detect(), ([], []))

    def test_roi_clipped_component_stays_a_review_observation(self):
        self.add_fruit(89, 79, 21, 15)
        measurements, masks = self.detect()
        self.assertEqual(len(measurements), 1)
        self.assertTrue(masks[0].any())
        self.assertEqual(measurements[0]["status"], "failed")
        self.assertIn("boundary", measurements[0]["reason"])
        self.assertEqual(measurements[0]["quality"], 0.)


class MultiMangoDecisionTest(unittest.TestCase):
    def setUp(self):
        self.config = {
            "max_grasp_short_axis_m": .072,
            "long_axis_cutoffs_m": [.103, .122],
            "grading_guard_band_m": .004,
        }
        self.evidence = dict(status="ok", long_axis_m=.094, short_axis_m=.065, thickness_m=.052,
                             uncertainty_m=.003, appearance="no_obvious_test_marker")

    def test_dimension_gate_uses_uncertainty_even_with_violet_marker(self):
        for width in (.070, .083):
            with self.subTest(width=width):
                evidence = {**self.evidence, "short_axis_m": width, "appearance": "synthetic_defect"}
                result = classify_target(evidence, self.config)
                self.assertEqual(result["bin"], "review")
                self.assertFalse(result["motion_authorized"])

    def test_eligible_violet_target_routes_to_reject(self):
        result = classify_target({**self.evidence, "appearance": "synthetic_defect"}, self.config)
        self.assertEqual(result["bin"], "reject")
        self.assertTrue(result["motion_authorized"])

    def test_width_upper_bound_can_equal_grasp_limit(self):
        result = classify_target({**self.evidence, "short_axis_m": .069}, self.config)
        self.assertEqual(result["bin"], "small")
        self.assertTrue(result["motion_authorized"])

    def test_unresolved_appearance_cannot_authorize_motion(self):
        result = classify_target({**self.evidence, "appearance": "uncertain"}, self.config)
        self.assertEqual(result["bin"], "review")
        self.assertFalse(result["motion_authorized"])

    def test_eligible_size_grade_and_guard_band(self):
        self.assertEqual(classify_target(self.evidence, self.config)["bin"], "small")
        guarded = classify_target({**self.evidence, "long_axis_m": .104}, self.config)
        self.assertEqual(guarded["bin"], "review")
        self.assertFalse(guarded["motion_authorized"])

    def test_plan_envelope_excludes_thickness_outliers(self):
        config = {**self.config, "grasp_envelope_m": {"thickness_m": [.040, .070]}}
        result = classify_target({**self.evidence, "thickness_m": .085}, config)
        self.assertEqual(result["bin"], "review")
        self.assertFalse(result["motion_authorized"])

    def test_failed_or_nonfinite_measurement_cannot_authorize_motion(self):
        for evidence in (dict(status="failed", reason="incomplete observation"),
                         {**self.evidence, "short_axis_m": float("nan")}):
            with self.subTest(evidence=evidence):
                result = classify_target(evidence, self.config)
                self.assertEqual(result["bin"], "review")
                self.assertFalse(result["motion_authorized"])


class MangoTrackerTest(unittest.TestCase):
    def observation(self, x, width=.066):
        return dict(status="ok", center_world_m=[x, .25, .75], long_axis_m=.10,
                    short_axis_m=width, thickness_m=.064)

    def test_ids_follow_dimensions_when_nearby_observations_swap_order(self):
        tracker = MangoTracker()
        left, right = tracker.update([self.observation(.52), self.observation(.54, .087)])
        observations = tracker.update([self.observation(.527, .087), self.observation(.537)])
        self.assertEqual([item["track_id"] for item in observations], [right["track_id"], left["track_id"]])

    def test_incomplete_id_survives_a_missing_observation(self):
        tracker = MangoTracker()
        original = tracker.update([self.observation(.52)])[0]
        self.assertEqual(tracker.update([]), [])
        seen_again = tracker.update([self.observation(.521)])[0]
        self.assertEqual(seen_again["track_id"], original["track_id"])

    def test_completed_ids_are_never_reused(self):
        tracker = MangoTracker()
        original = tracker.update([self.observation(.52)])[0]
        tracker.mark_completed(original["track_id"])
        new = tracker.update([self.observation(.521)])[0]
        self.assertNotEqual(new["track_id"], original["track_id"])
