"""Detect, grade, and track mangoes in a calibrated fixed-camera infeed."""
import math

import cv2
import numpy as np

from fruit_sorting.perception.mango_rgbd import (
    DIMENSION_ENVELOPE_M,
    above_table_cloud,
    classify_route,
    infeed_components,
    measure_component,
)


def detect_mangoes(rgb, depth, camera, table_z, rois):
    """Return calibrated observations and their corresponding valid-depth masks."""
    cloud, above = above_table_cloud(rgb, depth, camera, table_z)
    x, y = cloud[..., :2].transpose(2, 0, 1)
    roi_margin = np.full(depth.shape, -np.inf)
    for left, right, bottom, top in rois:
        margin = np.minimum(np.minimum(x - left, right - x), np.minimum(y - bottom, top - y))
        np.maximum(roi_margin, margin, out=roi_margin)
    seed = above & (roi_margin > 0.)
    labels, stats, candidates = infeed_components(seed)
    detections, masks = [], []
    if not candidates:
        return detections, masks

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    for label in candidates:
        u, v, width, height, area = map(int, stats[label])
        mask = (labels == label) & seed
        result = measure_component(cloud[mask], mask, area, hsv, depth, camera, table_z)
        touches_frame = u == 0 or v == 0 or u + width == camera.width or v + height == camera.height
        if touches_frame or np.any(roi_margin[mask] < .004):
            result.update(status="failed", reason="Mango component touches the calibrated infeed or image boundary")
        result["quality"] = result["depth_occupancy"] if result["status"] == "ok" else 0.
        result["bbox_xyxy"] = [u, v, u + width, v + height]
        detections.append(result)
        masks.append(mask)
    return detections, masks


def classify_target(measurement, config):
    """Require verified dimensions and a decisive grade before authorizing motion."""
    if measurement.get("status") != "ok":
        return dict(bin="review", motion_authorized=False,
                    reason=measurement.get("reason") or "RGB-D measurement is incomplete")

    envelope = {**DIMENSION_ENVELOPE_M, **config.get("grasp_envelope_m", {})}
    uncertainty = measurement.get("uncertainty_m", np.nan)
    if not np.isfinite(uncertainty) or uncertainty < 0:
        return dict(bin="review", motion_authorized=False, reason="RGB-D dimension uncertainty is unavailable")
    for key, (minimum, maximum) in envelope.items():
        measured = measurement.get(key, np.nan)
        if not minimum <= measured <= maximum:
            dimension = key.removesuffix("_m").replace("_", " ")
            return dict(bin="review", motion_authorized=False,
                        reason=f"Measured {dimension} is outside the grasp planning envelope")

    width = measurement["short_axis_m"]
    limit = config.get("max_grasp_short_axis_m", .072)
    if width + uncertainty > math.nextafter(limit, math.inf):
        reason = (f"Measured short axis plus uncertainty ({1000 * width:.1f} + {1000 * uncertainty:.1f} mm) "
                  f"exceeds the {1000 * limit:.1f} mm grasp limit")
        return dict(bin="review", motion_authorized=False, reason=reason)

    if measurement.get("appearance") not in ("synthetic_defect", "no_obvious_test_marker"):
        return dict(bin="review", motion_authorized=False, reason="RGB appearance evidence is inconclusive")
    route = classify_route(measurement, config["long_axis_cutoffs_m"], config["grading_guard_band_m"])
    if route["bin"] == "review":
        route["motion_authorized"] = False
    return route


class MangoTracker:
    """Associate successive views of stationary infeed fruit in calibrated units."""

    def __init__(self, center_tolerance_m=.035, dimension_tolerance_m=.020):
        self.center_tolerance_m = center_tolerance_m
        self.dimension_tolerance_m = dimension_tolerance_m
        self._tracks = {}
        self._next_id = 1

    def update(self, observations):
        """Return observations in input order, identified by their persistent track IDs."""
        observations = list(observations)
        features = [self._features(observation) for observation in observations]
        pairs = []
        for index, (center, dimensions) in enumerate(features):
            for track_id, (known_center, known_dimensions) in self._tracks.items():
                distance = np.linalg.norm(center - known_center)
                if not distance <= self.center_tolerance_m:
                    continue
                dimension_cost = 0.
                if dimensions is not None and known_dimensions is not None:
                    difference = np.abs(dimensions - known_dimensions)
                    if np.any(difference > self.dimension_tolerance_m):
                        continue
                    dimension_cost = np.mean(difference) / self.dimension_tolerance_m
                pairs.append((distance / self.center_tolerance_m + dimension_cost, track_id, index))

        assigned = {}
        matched_ids = set()
        for _, track_id, index in sorted(pairs):
            if index not in assigned and track_id not in matched_ids:
                assigned[index] = track_id
                matched_ids.add(track_id)

        tracked = []
        for index, (observation, (center, dimensions)) in enumerate(zip(observations, features)):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
            previous = self._tracks.get(track_id)
            if previous is None or dimensions is not None or previous[1] is None:
                self._tracks[track_id] = (center, dimensions)
            tracked.append({**observation, "track_id": track_id})
        return tracked

    def mark_completed(self, track_id):
        """Retire a track after its fruit has left the infeed."""
        self._tracks.pop(track_id, None)

    @staticmethod
    def _features(observation):
        center = np.asarray(observation.get("center_world_m", [np.nan] * 3), dtype=float)
        dimensions = np.array([observation.get(key, np.nan) for key in DIMENSION_ENVELOPE_M])
        if observation.get("status") != "ok" or not np.all(np.isfinite(dimensions)):
            dimensions = None
        return center, dimensions
