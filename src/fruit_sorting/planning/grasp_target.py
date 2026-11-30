"""Data passed to the grasp planner, independent of simulator body state."""
from dataclasses import dataclass
from collections.abc import Mapping

import numpy as np


@dataclass(frozen=True)
class GraspTarget:
    label: str
    center_m: tuple[float, float, float]
    axes_m: tuple[float, float, float]
    source: str


def position_target(message, workspace_m):
    """Validate the world-frame fruit center before planning or moving the arm."""
    if not isinstance(message, Mapping) or message.get("valid") is not True:
        raise ValueError("Target valid must be true")
    if message.get("source") not in ("vision", "sim_ground_truth"):
        raise ValueError("Target source must be vision or sim_ground_truth")
    center = message.get("position_world_m")
    if (not isinstance(center, (list, tuple)) or len(center) != 3
            or any(type(value) not in (float, int) for value in center)):
        raise ValueError("Target position_world_m must be a vector of three numbers")
    try:
        center = np.asarray(center, dtype=float)
    except OverflowError as exc:
        raise ValueError("Target position_world_m must be finite") from exc
    if not np.isfinite(center).all():
        raise ValueError("Target position_world_m must be finite")
    lower, upper = workspace_m
    if np.any(center < lower) or np.any(center > upper):
        raise ValueError("Target position_world_m is outside the configured workspace")
    return tuple(map(float, center))


def vision_target(result):
    detections = result["detections"]
    if len(detections) != 1:
        raise ValueError(f"Vision requires one target, found {len(detections)}")
    detection = detections[0]
    center = np.asarray(detection["center_world_m"])
    axes = np.asarray(detection["axes_m"])
    if (result["status"] != "ok" or detection["label"] == "unknown"
            or not np.isfinite(detection["quality"]) or detection["quality"] < .55
            or not np.isfinite(center).all() or not np.isfinite(axes).all()
            or np.any(axes < .020) or np.any(axes > .055)):
        raise ValueError("Vision detection is uncertain or outside the calibrated hand size")
    return GraspTarget(detection["label"], tuple(center), tuple(axes), "RGB-D")
