"""Tune existing grasp waypoints and engineering limits for a detected target."""
import numpy as np


def open_pose(axes):
    # Retain the neutral pose for larger fruit. Small fruit can start slightly flexed.
    pose = np.zeros(22)
    pose[[7, 11, 15, 20]] = np.clip((.035 - max(axes[:2])) * 6., 0., .035)
    return pose


def travel_offsets(axes, lift, move, seat):
    horizontal_radius = max(axes[:2])
    return (lift + [0., 0., max(0., horizontal_radius - .035)],
            move.copy(), seat.copy())
