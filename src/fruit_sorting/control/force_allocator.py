"""Bounded, geometry-weighted normal force allocation for position servos."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Allocation:
    targets: np.ndarray
    feasible: bool
    status: str
    support_n: float


class ForceAllocator:
    """Solve a diagonal convex objective with one shared support inequality."""

    def __init__(self, slew_n_s=2., preload_n=.24, overload_relief_n=.18):
        if not np.isfinite([slew_n_s, preload_n, overload_relief_n]).all() or min(
                slew_n_s, preload_n, overload_relief_n) <= 0.:
            raise ValueError("Allocation rates, preload and relief must be positive")
        self.slew = slew_n_s
        self.preload = preload_n
        self.relief = overload_relief_n

    def solve(self, previous, measured, active, capacity, risk, confidence, caps, required, dt,
              *, reference=None, floor=None):
        enabled = np.asarray(active, dtype=bool)
        arrays = [np.asarray(values, dtype=float) for values in
                  (previous, measured, capacity, risk, confidence, caps)]
        previous, measured, capacity, risk, confidence, caps = arrays
        reference = previous if reference is None else np.asarray(reference, dtype=float)
        floor = np.full(5, self.preload) if floor is None else np.asarray(floor, dtype=float)
        if any(values.shape != (5,) for values in [enabled, *arrays, reference, floor]):
            raise ValueError("Expected five values for each finger input")
        if (not all(np.isfinite(values).all() for values in arrays + [reference, floor]) or dt <= 0.
                or not np.isfinite([required, dt]).all() or np.any(caps < 0.) or np.any(previous < 0.)):
            fallback = np.where(enabled, np.minimum(np.nan_to_num(previous, posinf=0.).clip(min=0.),
                                                    np.nan_to_num(caps, posinf=0.).clip(min=0.)), 0.)
            return Allocation(fallback, False, "invalid_input", 0.)
        caps = np.where(enabled, caps, 0.)
        capacity = np.where(enabled, np.maximum(0., capacity), 0.)
        old = np.minimum(previous, caps)
        low = np.maximum(0., old - dt * self.slew)
        high = np.minimum(caps, old + dt * self.slew)
        low = np.minimum(high, np.maximum(low, np.minimum(caps, np.maximum(floor, self.preload))))
        overload = enabled & (measured > caps)
        high[overload] = np.minimum(high[overload], np.maximum(low, old - self.relief)[overload])
        recovery_caps = caps.copy()
        recovery_caps[overload] = high[overload]
        risk = np.clip(risk, 0., 1.)
        confidence = np.clip(confidence, 0., 1.)
        # Use reliable pads to replace load compromised at high-risk contacts.
        support = capacity * (1. - .25 * risk) * (.85 + .15 * confidence)
        hessian = 2.05 + .40 * risk + .20 * (1. - confidence)
        objective_center = (1.22 * reference + .65 * old + .18 * self.preload) / hessian
        result = np.clip(objective_center, low, high)
        if recovery_caps @ support < required - 1e-9:
            fallback = np.clip(np.minimum(reference, old), low, high)
            return Allocation(fallback, False, "support_capacity", float(support @ fallback))
        if high @ support < required - 1e-9:
            return Allocation(np.where(support > 0., high, result), True, "slew_limited", float(support @ high))
        if support @ result >= required:
            return Allocation(result, True, "optimal", float(support @ result))
        direction = support / hessian
        contributing = direction > 0.
        right = float(np.max((high[contributing] - objective_center[contributing]) / direction[contributing]))
        left = 0.
        for _ in range(30):
            multiplier = (left + right) / 2.
            target = np.clip(objective_center + multiplier * direction, low, high)
            if support @ target >= required:
                right = multiplier
            else:
                left = multiplier
        target = np.clip(objective_center + right * direction, low, high)
        return Allocation(target, True, "optimal", float(support @ target))
