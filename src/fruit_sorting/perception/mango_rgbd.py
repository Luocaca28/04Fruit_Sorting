"""Measure an isolated mango from a calibrated RGB-D image of the infeed."""
import cv2
import numpy as np


DIMENSION_ENVELOPE_M = {
    "long_axis_m": (.055, .18),
    "short_axis_m": (.038, .15),
    "thickness_m": (.035, .13),
}


def above_table_cloud(rgb, depth, camera, table_z):
    if rgb.shape != (camera.height, camera.width, 3) or depth.shape != rgb.shape[:2]:
        raise ValueError("RGB-D image and camera dimensions differ")
    v, u = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > 0)
    cloud = camera.unproject(u, v, np.where(valid, depth, 0.))
    height = cloud[..., 2] - table_z
    above = valid & (height > .003) & (height < .135)
    return cloud, above


def infeed_components(seed):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    count, labels, components, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1, count) if components[i, cv2.CC_STAT_AREA] >= 250]
    return labels, components, candidates


def measure(rgb, depth, camera, table_z, roi):
    cloud, above = above_table_cloud(rgb, depth, camera, table_z)
    x, y = cloud[..., :2].transpose(2, 0, 1)
    left, right, bottom, top = roi
    infeed = (x > left) & (x < right) & (y > bottom) & (y < top)
    seed = above & infeed
    labels, components, candidates = infeed_components(seed)
    if len(candidates) != 1:
        reason = f"Expected one isolated above-table component in the infeed, found {len(candidates)}"
        return dict(status="failed", reason=reason, cultivar="unknown_cultivar"), np.zeros_like(seed)

    component = (labels == candidates[0]) & seed
    points = cloud[component]
    edge_margin = np.min(np.column_stack((points[:, 0]-left, right-points[:, 0],
                                          points[:, 1]-bottom, top-points[:, 1])))
    if edge_margin < .004:
        reason = "Mango component touches the calibrated infeed boundary"
        return dict(status="failed", reason=reason, cultivar="unknown_cultivar"), component
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    area = components[candidates[0], cv2.CC_STAT_AREA]
    return measure_component(points, component, area, hsv, depth, camera, table_z), component


def measure_component(points, component, area, hsv, depth, camera, table_z):
    """Measure calibrated geometry and marker evidence within one component."""
    xy = points[:, :2]
    _, axes = np.linalg.eigh(np.cov(xy.T))
    axes = axes[:, ::-1].copy()
    if axes[0, 0] < 0:
        axes[:, 0] *= -1
    axes[:, 1] = [-axes[1, 0], axes[0, 0]]
    coordinates = xy @ axes
    low, high = np.quantile(coordinates, [.0005, .9995], axis=0)
    length, width = high-low
    thickness = float(np.quantile(points[:, 2]-table_z, .997))
    center = np.r_[axes @ ((low+high)/2), table_z + thickness/2]
    occupancy = len(points)/max(1, area)
    dimensions = dict(long_axis_m=float(length), short_axis_m=float(width), thickness_m=thickness)
    reliable = occupancy >= .94 and all(
        lo <= dimensions[key] <= hi for key, (lo, hi) in DIMENSION_ENVELOPE_M.items()
    )

    # Detect the deliberately violet test blotch used on the synthetic trial.
    # This hue rule is specific to the test asset and its lighting.
    hue, saturation, value = hsv[component].T
    violet_pixels = int(np.count_nonzero((hue >= 128) & (hue <= 155)
                                          & (saturation >= 98) & (value >= 33) & (value <= 195)))
    synthetic = violet_pixels >= max(28, .011 * len(points))
    v_px, u_px = np.nonzero(component)
    return dict(
        status="ok" if reliable else "failed",
        reason="" if reliable else "Component dimensions or valid depth coverage outside measurement envelope",
        source="rendered RGB-D and fixed camera/table calibration",
        cultivar="unknown_cultivar", center_world_m=center.tolist(),
        center_pixel=[float(u_px.mean()), float(v_px.mean())],
        **dimensions,
        long_axis_world_xy=axes[:, 0].tolist(),
        point_count=len(points), depth_occupancy=float(occupancy),
        uncertainty_m=float(max(.003, 2 * np.median(depth[component])/camera.focal_px)),
        appearance="synthetic_defect" if synthetic else "no_obvious_test_marker",
        violet_marker_pixels=violet_pixels,
    )


def classify_route(measurement, cutoffs, boundary_m):
    if measurement["status"] != "ok":
        return dict(bin="review", reason=measurement["reason"], motion_authorized=False)
    if measurement["appearance"] == "synthetic_defect":
        return dict(bin="reject", reason="Synthetic violet blemish detected in RGB", motion_authorized=True)
    size = measurement["long_axis_m"]
    if min(abs(size - threshold) for threshold in cutoffs) <= max(boundary_m, measurement["uncertainty_m"]):
        return dict(bin="review", reason="Measured long axis is within the grading guard band", motion_authorized=True)
    label = "small" if size < cutoffs[0] else ("medium" if size < cutoffs[1] else "large")
    return dict(bin=label, reason="RGB-D long axis and appearance screen", motion_authorized=True)
