"""Filter and monitor opposing groups of scalar normal-load measurements."""

from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class TactileSettings:
    time_constant_s: float
    contact_on_n: float
    contact_off_n: float
    engage_s: float
    disengage_s: float
    imbalance_ratio: float
    pad_limit_n: float
    total_limit_n: float

    def __post_init__(self):
        if not (self.time_constant_s > 0 and 0 <= self.contact_off_n < self.contact_on_n
                and min(self.engage_s, self.disengage_s) >= 0 and 0 < self.imbalance_ratio < 1
                and self.contact_on_n < self.pad_limit_n <= self.total_limit_n
                and all(isfinite(value) for value in vars(self).values())):
            raise ValueError("Invalid tactile settings")


@dataclass(frozen=True)
class TactileState:
    timestamp: float
    raw_forces: tuple[float, ...]
    filtered_forces: tuple[float, ...]
    raw_left_force: float
    raw_right_force: float
    left_force: float
    right_force: float
    total_force: float
    force_imbalance: float
    left_contact: bool
    right_contact: bool
    contact_lost: bool
    imbalanced: bool
    abnormal_force: bool
    invalid_sample: bool

    @property
    def contact_detected(self):
        return self.left_contact or self.right_contact

    @property
    def bilateral_contact(self):
        return self.left_contact and self.right_contact

    @property
    def single_side_contact(self):
        return self.left_contact != self.right_contact


class TactileMonitor:
    def __init__(self, settings, *, left=(0,), right=(1,)):
        indices = (*left, *right)
        if not left or not right or sorted(indices) != list(range(len(indices))):
            raise ValueError("Opposing groups must partition all input channels")
        self.settings, self.groups, self.channels = settings, (left, right), len(indices)
        self.reset()

    def reset(self):
        self.timestamp = None
        self.filtered = (0.,) * self.channels
        self.contact = [False, False]
        self.pending = [None, None]

    def update(self, timestamp, forces):
        c = self.settings
        t = float(timestamp)
        raw = tuple(map(float, forces))
        if len(raw) != self.channels or not isfinite(t) or (self.timestamp is not None and t < self.timestamp):
            raise ValueError("Invalid channel count or tactile timestamp")
        valid = all(isfinite(value) and value >= 0 for value in raw)
        was_bilateral = all(self.contact)
        if valid:
            alpha = 1. if self.timestamp is None else 1. - exp(-(t - self.timestamp) / c.time_constant_s)
            self.filtered = tuple(last + alpha * (value - last)
                                  for last, value in zip(self.filtered, raw))
        left, right = (sum(self.filtered[i] for i in group) for group in self.groups)
        raw_left, raw_right = (sum(raw[i] for i in group) for group in self.groups)
        if valid:
            for i, force in enumerate((left, right)):
                active = self.contact[i]
                crossed = force <= c.contact_off_n if active else force >= c.contact_on_n
                if not crossed:
                    self.pending[i] = None
                    continue
                if self.pending[i] is None:
                    self.pending[i] = t
                dwell = c.disengage_s if active else c.engage_s
                if t - self.pending[i] >= dwell - 1e-9:
                    self.contact[i] = not active
                    self.pending[i] = None
        else:
            self.pending = [None, None]
        self.timestamp = t
        total = left + right
        imbalance = abs(left - right) / total if total else 0.
        return TactileState(t, raw, self.filtered, raw_left, raw_right, left, right, total, imbalance,
                            *self.contact, was_bilateral and not all(self.contact),
                            self.contact[0] != self.contact[1] or (all(self.contact) and imbalance >= c.imbalance_ratio),
                            not valid or max(raw) > c.pad_limit_n or raw_left + raw_right > c.total_limit_n,
                            not valid)
