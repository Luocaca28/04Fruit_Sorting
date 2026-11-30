"""Fast tactile risk estimates and bounded normal-force reserves."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReflexObservation:
    normal_n: np.ndarray
    tangent_n: np.ndarray
    speed_m_s: np.ndarray
    confidence: np.ndarray
    points_m: np.ndarray
    normals: np.ndarray
    center_m: np.ndarray
    room: np.ndarray
    valid: bool = True


@dataclass(frozen=True)
class ReflexOptions:
    max_reserve_n: float = .42
    fixed_reserve_n: float = .14
    enter_risk: float = .48
    exit_risk: float = .25
    enter_dwell_s: float = .008
    min_active_s: float = .10
    max_active_s: float = .26
    clear_dwell_s: float = .040
    loss_dwell_s: float = .064
    up_n_s: float = 25.
    down_n_s: float = 3.
    filter_s: float = .006
    baseline_s: float = .24
    contact_floor_n: float = .065
    confidence_floor: float = .25
    room_scale: float = .045
    moment_arm_m: float = .04
    balance_weight: float = .30


class TactileReflex:
    def __init__(self, friction_prior, options=None, *, adaptive_reserve=True, coordinate=True):
        self.options = options or ReflexOptions()
        self.mu = friction_prior
        self.adaptive_reserve = adaptive_reserve
        self.coordinate = coordinate
        self.activations = 0
        self.disarm()

    def disarm(self):
        self.state = 'Stable'
        self.time = self.since_warning = self.since_clear = self.since_loss = self.started = None
        self.dt = 0.
        self.risk = np.zeros(5)
        self.delta_n = np.zeros(5)
        self.effective = np.zeros(5, dtype=bool)
        self.warmed = np.zeros(5, dtype=bool)
        self.normal = np.zeros(5)
        self.utilization = np.zeros(5)
        self.quiet_utilization = np.zeros(5)
        self.geometry = np.zeros((6, 5))
        self.opposition = np.zeros((5, 5))
        self.loss_detected = False
        self.observation = None
        self.applied_time = None

    def observe(self, now, observation, *, global_residual_severe=False):
        opt = self.options
        self.dt = .004 if self.time is None else float(np.clip(now - self.time, .001, .016))
        self.time, self.observation = now, observation
        alpha = self.dt / (self.dt + opt.filter_s)
        normal = observation.normal_n
        effective = (normal >= opt.contact_floor_n) & (observation.confidence >= opt.confidence_floor)
        first = effective & ~self.warmed
        raw_utilization = np.divide(observation.tangent_n, self.mu * np.maximum(normal, opt.contact_floor_n))
        previous = self.normal.copy()
        self.normal += alpha * (normal - self.normal)
        self.normal[first] = normal[first]
        self.utilization += alpha * (raw_utilization - self.utilization)
        self.utilization[first] = self.quiet_utilization[first] = raw_utilization[first]
        self.warmed = effective
        falling = np.maximum(previous - self.normal, 0.) / self.dt
        falling[first] = 0.
        innovation = np.maximum(self.utilization - self.quiet_utilization - .045, 0.)
        slide = np.clip(observation.speed_m_s / .050, 0., 1.)
        unload = np.clip(falling / 8., 0., 1.)
        self.risk = np.where(effective, .48 * np.clip(innovation / .30, 0., 1.) +
                             .44 * unload + .08 * slide, 0.)
        quiet = effective & (self.risk < opt.exit_risk)
        if self.state == 'Stable':
            self.quiet_utilization[quiet] += self.dt / (opt.baseline_s + self.dt) * (
                self.utilization[quiet] - self.quiet_utilization[quiet])
        self.effective = effective
        directions = observation.normals
        self.opposition = np.where(effective[:, None] & effective, -(directions @ directions.T), 0.)
        moments = np.cross(observation.points_m - observation.center_m, directions) / opt.moment_arm_m
        self.geometry = np.concatenate((directions, moments), axis=1).T * effective
        confidence = observation.confidence
        credible = effective & (confidence >= max(.45, opt.confidence_floor))
        triggering = np.max(self.risk[credible], initial=0.) >= opt.enter_risk
        triggered_group = np.count_nonzero(credible & (self.risk > .34)) >= 2
        no_opposition = np.max(self.opposition) < .30
        weak = np.count_nonzero(effective) < 3 or no_opposition
        available_room = np.max(observation.room[effective], initial=0.)
        motion = np.max(observation.speed_m_s[effective], initial=0.)
        corroborated = global_residual_severe and (no_opposition or available_room < .005 or motion > .015)
        self._transition(now, triggering or triggered_group, weak, corroborated)

    def _transition(self, now, warning, weak, corroborated):
        opt = self.options
        clear = np.max(self.risk) < opt.exit_risk and not weak
        self.since_clear = (now if self.since_clear is None else self.since_clear) if clear else None
        if self.state == 'Stable' and warning:
            self.state, self.since_warning = 'Warning', now
        elif self.state == 'Warning':
            if not warning:
                self.state = 'Stable'
            elif now - self.since_warning >= opt.enter_dwell_s - 1e-9:
                self.state, self.started = 'Reflex', now
                self.activations += 1
        elif self.state == 'Reflex':
            elapsed = now - self.started
            if elapsed >= opt.max_active_s or (elapsed >= opt.min_active_s and self.since_clear is not None
                                                and now - self.since_clear >= opt.clear_dwell_s):
                self.state = 'Recovering'
        if self.started is not None and self.state in {'Reflex', 'Recovering', 'Infeasible'}:
            self.since_loss = (now if self.since_loss is None else self.since_loss) if weak else None
            if self.since_loss is not None and now - self.since_loss >= opt.loss_dwell_s:
                self.state = 'Infeasible' if corroborated else 'Recovering'
                self.loss_detected = True
            elif self.state in {'Recovering', 'Infeasible'} and self.since_clear is not None and (
                    now - self.since_clear >= opt.clear_dwell_s and not np.any(self.delta_n > 1e-9)):
                self.state, self.started, self.loss_detected = 'Stable', None, False

    def command(self, baseline, cap_n):
        if self.started is None or not self.observation.valid:
            return baseline

        opt = self.options
        obs = self.observation
        room = np.clip(obs.room / opt.room_scale, 0., 1.)
        cap = np.minimum(np.maximum(cap_n - np.maximum(baseline, obs.normal_n), 0.), opt.max_reserve_n * room)
        cap = np.where(self.effective, cap, 0.)
        if self.applied_time == self.time:
            self.delta_n = np.minimum(self.delta_n, cap)
            return np.where(self.effective, np.minimum(baseline + self.delta_n, cap_n), 0.)
        target = np.zeros(5)
        if self.state == 'Reflex':
            severity = np.maximum(self.risk, .28)
            magnitude = (opt.max_reserve_n * np.clip(.40 + .85 * severity, 0., 1.)
                         if self.adaptive_reserve else np.full(5, opt.fixed_reserve_n))
            demand = magnitude * np.where(self.effective, np.clip(severity / .65, 0., 1.), 0.)
            demand *= obs.confidence
            target = demand.copy()
            if self.coordinate:
                opponents = np.maximum(self.opposition - .25, 0.) * (cap > 0.)
                sharing = opponents / np.maximum(opponents.sum(axis=1, keepdims=True), 1e-8)
                target += .85 * sharing.T @ demand
                target = np.where(opponents.any(axis=1), target, 0.)
                hessian = opt.balance_weight * (self.geometry.T @ self.geometry)
                step = 1. / (1. + np.max(np.sum(np.abs(hessian), axis=1)))
                proposal = target.copy()
                for _ in range(6):
                    target = np.clip(target - step * (target - proposal + hessian @ target), 0., cap)
        self.applied_time = self.time
        change = np.clip(target - self.delta_n, -opt.down_n_s * self.dt, opt.up_n_s * self.dt)
        self.delta_n = np.clip(self.delta_n + change, 0., cap)
        return np.where(self.effective, np.minimum(baseline + self.delta_n, cap_n), 0.)
