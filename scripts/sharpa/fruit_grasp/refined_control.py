"""Dwell gates for opposition and table-backed force transfer."""

import numpy as np


def choose_output_folder(root, render_only, token):
    """Keep an existing simulation/video set intact on the next run."""
    if render_only:
        return root
    if any((root/name).exists() for name in ("grasp.xml", "grasp_trajectory.csv",
                                              "grasp_humanlike_five_finger.mp4")):
        return root/f"run_{token}"
    return root


def imbalance_open_rate(displacement_xy, finger_force_world, deadband_m, gain, maximum):
    distance = np.linalg.norm(displacement_xy)
    if distance <= deadband_m:
        return 0.
    pushing_force = np.dot(np.asarray(finger_force_world)[:2],
                           np.asarray(displacement_xy)/distance)
    return float(np.clip(gain*(distance-deadband_m)*max(0., pushing_force), 0., maximum))


class OppositionGate:
    def __init__(self, force_n, dwell_s):
        self.force_n = force_n
        self.dwell_s = dwell_s
        self.elapsed = 0.
        self.latched = False

    def update(self, thumb_normal_n, dt):
        if not self.latched:
            self.elapsed = self.elapsed + dt if thumb_normal_n >= self.force_n else 0.
            self.latched = self.elapsed >= self.dwell_s
        return self.latched


class SupportTransfer:
    def __init__(self, normal_n, clearance_m, dwell_s, ramp_s):
        self.normal_n = normal_n
        self.clearance_m = clearance_m
        self.dwell_s = dwell_s
        self.ramp_s = ramp_s
        self.elapsed = 0.
        self.fraction = 0.

    def update(self, table_normal_n, clearance_m, dt):
        supported = table_normal_n >= self.normal_n and abs(clearance_m) <= self.clearance_m
        self.elapsed = self.elapsed + dt if supported else 0.
        if self.elapsed >= self.dwell_s:
            self.fraction = min(1., self.fraction + dt/self.ramp_s)
        elif not supported:
            self.fraction = max(0., self.fraction - dt/self.ramp_s)
        return self.fraction
