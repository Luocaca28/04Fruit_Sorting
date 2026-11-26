"""Rate-form proportional normal-load control in calibrated closing coordinates."""

from dataclasses import dataclass
from math import isfinite

import numpy as np


@dataclass(frozen=True)
class ForceSettings:
    seek_rate: float
    one_side_rate: float
    deadband_n: float
    kp: float
    close_rate: float
    open_rate: float
    seek_load_n: float
    min_progress: float
    max_progress: float

    def __post_init__(self):
        if not (0 < self.one_side_rate <= self.seek_rate and self.deadband_n >= 0
                and min(self.kp, self.close_rate, self.open_rate, self.seek_load_n) > 0
                and self.min_progress < self.max_progress
                and all(isfinite(value) for value in vars(self).values())):
            raise ValueError("Invalid grasp force settings")


class ForceController:
    """A positive progress increment closes along the calibrated per-digit synergy."""

    def __init__(self, settings, targets, *, soft_pad_n=2.):
        self.settings = settings
        self.targets = np.asarray(targets, dtype=float)
        self.soft_pad_n = float(soft_pad_n)
        if (self.targets.ndim != 1 or self.targets.size == 0 or not np.isfinite(self.targets).all()
                or not (0 < settings.seek_load_n < self.soft_pad_n < float("inf"))
                or np.any(self.targets <= settings.seek_load_n) or np.any(self.targets >= self.soft_pad_n)):
            raise ValueError("Targets must exceed pre-contact load and stay below the soft pad limit")

    def update(self, progress, filtered, bilateral, raw, dt):
        c = self.settings
        progress, load, raw = (np.asarray(values, dtype=float) for values in (progress, filtered, raw))
        if (not isfinite(dt) or dt <= 0 or any(values.shape != self.targets.shape or not np.isfinite(values).all()
                                               for values in (progress, load, raw))
                or min(load.min(), raw.min()) < 0):
            raise ValueError("Force controller requires one finite nonnegative load per target and a positive timestep")
        if bilateral:
            error = self.targets - load
            rates = np.clip(c.kp * error, -c.open_rate, c.close_rate)
            rates[np.abs(error) <= c.deadband_n] = 0.
        else:
            touching = load >= c.seek_load_n
            rate = c.one_side_rate if np.any(touching) else c.seek_rate
            rates = np.clip(c.kp * (c.seek_load_n - load), -c.open_rate, rate)
            rates[load < c.deadband_n] = rate
        rates[raw > self.soft_pad_n] = -c.open_rate
        return np.clip(progress + dt * rates, c.min_progress, c.max_progress)
