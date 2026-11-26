"""Geometry and support rules for gradual Panda–Sharpa grasp acquisition."""

import numpy as np


def geometry_fraction(axes, full_flatness):
    """Scale the clearance reserve by the observed vertical flattening."""
    return float(np.clip((1. - axes[2] / max(axes[:2])) / full_flatness, 0., 1.))


def ramp_targets(nominal, preload_n, elapsed_s, ramp_s):
    phase = np.clip(elapsed_s / ramp_s, 0., 1.)
    weight = phase**2 * (3. - 2. * phase)
    return preload_n + weight * (nominal - preload_n)


def support_confirmed(pad_force_world, table_n, expected_weight_n, limits):
    """Check load transfer and opposed lateral force during an active probe.

    Rows are forces exerted on the load by each virtual pad. The thumb is row 0.
    """
    if not (np.isfinite(table_n) and table_n >= 0 and np.isfinite(expected_weight_n)
            and expected_weight_n > 0 and np.isfinite(pad_force_world).all()):
        return False
    if (table_n > expected_weight_n * limits["max_table_weight_fraction"]
            or pad_force_world[:, 2].sum() < expected_weight_n * limits["min_hand_weight_fraction"]):
        return False
    thumb = pad_force_world[0, :2]
    opposition = pad_force_world[1:, :2].sum(axis=0)
    magnitudes = np.linalg.norm(thumb), np.linalg.norm(opposition)
    if min(magnitudes) < limits["min_opposed_force_n"]:
        return False
    return bool(thumb @ opposition <= -limits["min_opposition_cosine"] * np.prod(magnitudes))
