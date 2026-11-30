"""Per-pad friction utilization and motion evidence with hysteresis."""

from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class SlipReading:
    risk: float
    utilization: float
    warning: bool
    contact_lost: bool


class SlipEstimator:
    def __init__(self, friction_prior=.70):
        if not isfinite(friction_prior) or friction_prior <= 0.:
            raise ValueError("Friction prior must be positive")
        self.mu = friction_prior
        self.risk = 0.
        self.count = 0
        self.warning = False
        self.dwell = 0.

    def update(self, normal, tangent, speed, force_rate, count, dt, tangent_rate=0.):
        if not all(isfinite(x) for x in (normal, tangent, speed, force_rate, dt, tangent_rate)) or dt <= 0:
            return SlipReading(self.risk, 0., self.warning, False)
        count = count if normal >= .10 else 0
        lost = bool(self.count and not count)
        rho = min(2., max(0., tangent) / (self.mu * normal + 1e-6)) if count else 0.
        motion = min(1., max(0., speed) / .018)
        trend = min(1., max(0., -force_rate, tangent_rate) / 15.)
        churn = .15 if 0 < count < self.count else 0.
        signal = min(1., .57 * rho + .36 * motion + .12 * trend + churn) if count else 0.
        self.risk += (1. - exp(-dt / .055)) * (signal - self.risk)
        if lost:
            self.risk = max(.80, self.risk)
            self.warning = True
        threshold_met = self.risk < .40 if self.warning else self.risk > .68
        self.dwell = self.dwell + dt if threshold_met else 0.
        if self.dwell + 1e-9 >= (.12 if self.warning else .06):
            self.warning = not self.warning
            self.dwell = 0.
        self.count = count
        return SlipReading(self.risk, rho, self.warning, lost)
