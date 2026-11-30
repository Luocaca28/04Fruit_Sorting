"""Sliding-window fit of the observed, effective normal contact response."""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProbeSample:
    force_n: float
    position_fruit: tuple[float, float, float]
    normal_fruit: tuple[float, float, float]
    closing_m_s: float


@dataclass(frozen=True)
class ContactProperty:
    stiffness_n_m: float | None = None
    confidence: float = 0.
    compression_m: float | None = None


class ContactPropertyEstimator:
    def __init__(self, window_s=.24, minimum_excitation_m=.000035):
        self.window_s = window_s
        self.minimum_excitation_m = minimum_excitation_m
        self.window = deque()
        self.reset()

    def reset(self):
        self.window.clear()
        self.elapsed = self.compression = 0.
        self.anchor = None

    def update(self, sample: ProbeSample | None, dt: float) -> ContactProperty:
        if (sample is None or not np.isfinite([sample.force_n, sample.closing_m_s, dt]).all()
                or dt <= 0. or not 0. <= sample.closing_m_s <= .008):
            self.reset()
            return ContactProperty()
        if self.anchor is not None and (np.linalg.norm(np.subtract(sample.position_fruit, self.anchor.position_fruit))
                                        > .0012 or np.dot(sample.normal_fruit, self.anchor.normal_fruit) < .97):
            self.reset()
        if self.anchor is None:
            self.anchor = sample
        else:
            self.compression += dt * .5 * (sample.closing_m_s + self.window[-1][3])
        self.elapsed += dt
        self.window.append((self.elapsed, self.compression, sample.force_n, sample.closing_m_s))
        while self.window[0][0] < self.elapsed - self.window_s:
            self.window.popleft()
        if len(self.window) < 6:
            return ContactProperty()
        x, y = np.asarray(self.window)[:, 1:3].T
        span = float(np.ptp(x))
        if span < self.minimum_excitation_m or np.ptp(y) < .025:
            return ContactProperty()
        dx, dy = x - x.mean(), y - y.mean()
        slope = float((dx @ dy) / (dx @ dx))
        residual = dy - slope * dx
        r2 = 1. - float((residual @ residual) / (dy @ dy))
        if slope <= 0. or r2 < .70:
            return ContactProperty()
        confidence = min(1., span / (3 * self.minimum_excitation_m)) * r2
        return ContactProperty(slope, confidence, span)
