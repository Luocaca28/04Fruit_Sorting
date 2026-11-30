"""Linear wrench allocation with a peak-load epigraph and explicit residuals."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class WrenchAllocation:
    targets: np.ndarray
    wrench: np.ndarray
    force_residual_n: float
    torque_residual_nm: float
    peak: float
    minimum_margin_n: float | None
    status: str

    @property
    def balanced(self):
        return self.status == "balanced"


class WrenchAllocator:
    def __init__(self, effort=.30, peak=1.4, smooth=.18, force_weight=18., torque_weight=7.,
                 force_tol_fraction=.10, torque_tol_fraction=.10, time_limit_s=.020):
        weights = (effort, peak, smooth, force_weight, torque_weight)
        if (not np.isfinite(weights).all() or min(weights) < 0.
                or min(force_tol_fraction, torque_tol_fraction, time_limit_s) <= 0.):
            raise ValueError("Invalid wrench allocator weights or tolerances")
        self.effort, self.peak, self.smooth, self.force_weight, self.torque_weight = weights
        self.force_tol_fraction = force_tol_fraction
        self.torque_tol_fraction = torque_tol_fraction
        self.time_limit_s = time_limit_s

    def solve(self, geometry, desired, mu, low, high, previous, weight, length):
        desired, mu, low, high, previous = (
            np.asarray(a, dtype=float) for a in (desired, mu, low, high, previous))
        contacts = len(geometry.fingers)
        if (desired.shape != (6,) or mu.shape != (contacts,)
                or any(a.shape != (5,) for a in (low, high, previous))
                or not all(np.isfinite(a).all() for a in (desired, mu, low, high, previous))
                or not np.isfinite([weight, length]).all() or min(weight, length) <= 0.
                or np.any(low < 0.) or np.any(high < low) or np.any(mu < 0.)):
            raise ValueError("Invalid wrench allocation inputs")

        def result(targets, wrench, status, margin=None):
            return WrenchAllocation(targets, wrench, float(np.linalg.norm(wrench[:3] - desired[:3])),
                                    float(np.linalg.norm(wrench[3:] - desired[3:])),
                                    float(targets.max(initial=0.)), margin, status)

        if not contacts or geometry.opposition < .25:
            return result(np.clip(previous, low, high), np.zeros(6), "fallback")
        # The eight-ray polygon is inscribed in the circular Coulomb cone.
        ray_count = 8
        angle = np.arange(ray_count) * (2. * np.pi / ray_count)
        rays = np.zeros((contacts, 3, ray_count))
        rays[:, 0] = 1.
        rays[:, 1] = mu[:, None] * np.cos(angle)
        rays[:, 2] = mu[:, None] * np.sin(angle)
        local = np.zeros((3 * contacts, ray_count * contacts))
        for i, basis in enumerate(rays):
            local[3 * i:3 * (i + 1), ray_count * i:ray_count * (i + 1)] = basis
        wrench_map = geometry.matrix @ local
        normal_map = geometry.normal_map() @ local
        scale = np.r_[np.full(3, weight), np.full(3, weight * length)]
        wrench = wrench_map / scale[:, None]
        goal = desired / scale
        # Variables [ray loads, maximum finger load, |normalized wrench error|, |target change|].
        i = ray_count * contacts
        a_ub = np.zeros((37, i + 12))
        a_ub[0:5, :i], a_ub[5:10, :i] = normal_map, -normal_map
        a_ub[10:15, :i], a_ub[10:15, i] = normal_map, -1.
        a_ub[15:21, :i], a_ub[21:27, :i] = wrench, -wrench
        a_ub[15:21, i+1:i+7] = a_ub[21:27, i+1:i+7] = -np.eye(6)
        a_ub[27:32, :i], a_ub[32:37, :i] = normal_map, -normal_map
        a_ub[27:32, i+7:] = a_ub[32:37, i+7:] = -np.eye(5)
        b_ub = np.r_[high, -low, np.zeros(5), goal, -goal, previous, -previous]
        objective = np.r_[self.effort * normal_map.sum(axis=0), self.peak,
                          np.repeat([self.force_weight, self.torque_weight], 3), np.full(5, self.smooth)]
        optimum = linprog(objective, A_ub=a_ub, b_ub=b_ub, bounds=(0., None),
                          method="highs", options={"time_limit": self.time_limit_s})
        if not optimum.success or not np.isfinite(optimum.x).all():
            return result(np.clip(previous, low, high), np.zeros(6), "fallback")
        load = optimum.x[:i]
        modeled = wrench_map @ load
        residual = (modeled - desired) / scale
        balanced = (np.linalg.norm(residual[:3]) <= self.force_tol_fraction
                    and np.linalg.norm(residual[3:]) <= self.torque_tol_fraction)
        margin = float(np.min(geometry.friction_margin(local @ load, mu)))
        return result(np.clip(normal_map @ load, low, high), modeled,
                      "balanced" if balanced else "relaxed", margin)
