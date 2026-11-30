"""OpenCV fruit segmentation and metric RGB-D geometry on a calibrated tabletop."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    focal_px: float
    optical_to_world: np.ndarray
    position_m: np.ndarray

    @property
    def intrinsics(self):
        return np.array([[self.focal_px, 0., (self.width-1)/2],
                         [0., self.focal_px, (self.height-1)/2], [0., 0., 1.]])

    def unproject(self, u, v, depth):
        cx, cy = self.intrinsics[:2, 2]
        points = np.stack(((u-cx)*depth/self.focal_px, (v-cy)*depth/self.focal_px, depth), axis=-1)
        return points @ self.optical_to_world.T + self.position_m


def fit_surface(points, table_z):
    """Fit an upright ellipsoid of revolution with its base on the table plane."""
    xy = points[:, :2]
    z = points[:, 2] - table_z
    center = np.mean(xy, axis=0)
    params = np.r_[center, np.mean(np.ptp(xy, axis=0))/2, np.percentile(z, 98)/2]
    for _ in range(18):
        cx, cy, radius, half_height = params
        x, y = (xy - [cx, cy]).T
        squared = x*x + y*y
        residual = squared/radius**2 + (z/half_height - 1)**2 - 1
        derivative = np.column_stack((-2*x/radius**2, -2*y/radius**2,
                                      -2*squared/radius**3,
                                      -2*z*(z/half_height-1)/half_height**2))
        weights = np.sqrt(np.minimum(1., .08/np.maximum(abs(residual), 1e-8)))
        delta = np.linalg.lstsq(derivative*weights[:, None], -residual*weights, rcond=None)[0]
        params += np.clip(delta, -.008, .008)
        params[2:] = np.clip(params[2:], .012, .075)
        if np.linalg.norm(delta) < 1e-7:
            break
    return params, float(np.median(abs(residual)))


def detect(rgb, depth, camera, table_z):
    """Only rendered pixels and camera/table calibration enter this function."""
    if rgb.shape != (camera.height, camera.width, 3) or depth.shape != rgb.shape[:2]:
        raise ValueError("RGB/depth dimensions differ from calibration")
    v, u = np.indices(depth.shape)
    cloud = camera.unproject(u, v, depth)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, value = cv2.split(hsv)
    warm = ((h <= 35) | (h >= 165)) & (s >= 64) & (value >= 35)
    above = (cloud[..., 2] > table_z+.004) & (cloud[..., 2] < table_z+.125)
    seed = (warm & above & np.isfinite(depth)).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
    detections, rejected = [], []
    for i in range(1, count):
        x, y, w, height, area = map(int, stats[i])
        if area < 220:
            continue
        component = labels == i
        mask = component & warm & above
        contours, _ = cv2.findContours(component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        circularity = float(4*np.pi*cv2.contourArea(contour)/max(perimeter**2, 1.))
        if len(contour) < 5 or min(w, height) < 16 or circularity < .58 or x == 0 or y == 0 or x+w >= camera.width or y+height >= camera.height:
            rejected.append({"bbox_xywh": [x, y, w, height], "reason": "incomplete or irregular component"})
            continue
        points = cloud[mask]
        if len(points) < 200:
            rejected.append({"bbox_xywh": [x, y, w, height], "reason": "insufficient metric depth"})
            continue
        (cx, cy, radius, half_height), residual = fit_surface(points[::max(1, len(points)//2500)], table_z)
        hue = h[mask].astype(float)
        hue[hue >= 165] -= 180
        hue_median = float(np.median(hue))
        ratio = half_height/radius
        quality = float(np.clip(min(circularity+.12, 1.-5*residual), 0., 1.))
        if hue_median >= 8 and .87 <= ratio <= 1.12:
            label = "orange"
        elif hue_median < 8 and radius >= .0354 and ratio >= .945:
            label = "apple"
        elif hue_median < 8 and radius <= .0354 and ratio <= .965:
            label = "tomato"
        else:
            label = "unknown"
        center_px = cv2.fitEllipse(contour)[0]
        detections.append(dict(label=label, center_pixel=list(center_px),
                               center_world_m=[float(cx), float(cy), float(table_z+half_height)],
                               axes_m=[float(radius), float(radius), float(half_height)],
                               diameter_m=float(2*radius), quality=quality, hue_opencv=hue_median,
                               circularity=circularity, height_to_width=float(ratio),
                               fit_median_residual=residual, bbox_xywh=[x, y, w, height]))
    if not detections:
        reason = "No complete above-table fruit component"
    elif any(detection["label"] == "unknown" for detection in detections):
        reason = "At least one fruit classification is ambiguous"
    else:
        reason = ""
    return dict(detections=detections, rejected=rejected, status="failed" if reason else "ok",
                failure_reason=reason)
