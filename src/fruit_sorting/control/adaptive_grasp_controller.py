"""Shared observation and allocation loop for the two grasp state machines."""

from time import perf_counter_ns

import numpy as np

from fruit_sorting.control.force_allocator import ForceAllocator
from fruit_sorting.sensing.contact_properties import ContactPropertyEstimator, ProbeSample
from fruit_sorting.sensing.slip_estimator import SlipEstimator


class AdaptiveGraspController:
    def __init__(self, config):
        self.config = config
        self.allocator = ForceAllocator(config["target_slew_n_s"], config["preload_n"])
        self.properties = [ContactPropertyEstimator() for _ in range(5)]
        self.slip = [SlipEstimator(config["friction_prior"]) for _ in range(5)]
        self.fingers = [None] * 5
        self.present_s = np.zeros(5)
        self.missing_s = np.zeros(5)
        self.infeasible_count = 0
        self.solve_count = 0
        self.reset_commands()

    def reset_commands(self):
        self.reference = None
        self.targets = None
        self.allocation = None
        self.solve_us = None
        self.last_solve = None
        self.infeasible_since = None

    def observe(self, contact, dt, probing):
        props, slip = [], []
        for i, (finger, prop, risk) in enumerate(zip(contact.fingers, self.properties, self.slip)):
            if contact.valid and finger.normal_force >= self.config["active_n"]:
                self.fingers[i] = finger
                self.present_s[i] += dt
                self.missing_s[i] = 0.
            else:
                self.missing_s[i] += dt
                if self.missing_s[i] >= self.config["contact_loss_dwell_s"]:
                    self.fingers[i] = None
                    self.present_s[i] = 0.
            probe = None
            if probing and contact.valid and finger.contact_count == 1 and finger.confidence >= .5:
                probe = ProbeSample(finger.normal_force, tuple(finger.position_fruit),
                                    tuple(finger.normal_fruit), finger.closing_speed)
            props.append(prop.update(probe, dt))
            slip.append(risk.update(finger.normal_force, finger.tangential_force, finger.tangential_speed,
                                    finger.force_rate, finger.contact_count if contact.valid else 0, dt,
                                    tangent_rate=finger.tangent_rate))
        self.contact, self.contact_properties, self.risk = contact, props, slip

    def command(self, now, starting_targets, settled_weight_n, soft_limit_n, *, acquire):
        c = self.config
        fingers = self.fingers
        measured = np.array([f.normal_force if f is not None else 0. for f in fingers])
        confidence = np.array([f.confidence if f is not None else 0. for f in fingers])
        confidence *= np.exp(-self.missing_s / c["contact_loss_dwell_s"])
        normals = np.array([f.normal_world if f is not None else [0.] * 3 for f in fingers])
        active = (measured >= c["active_n"]) & (self.present_s >= c["contact_dwell_s"])
        opposed = bool(active[0] and np.any(active[1:] & (normals[1:] @ normals[0] < -.30)))
        if self.reference is None:
            if not (acquire and self.contact.valid and opposed and active.sum() >= c["minimum_initial_pads"]
                    and settled_weight_n > 0.):
                return None
            self.reference = np.where(active, measured, 0.)
            # Start at the validated arrangement while tracking actual load for the trust region.
            self.targets = np.asarray(starting_targets, dtype=float).copy()
        period = c["allocation_period_s"]
        dt = period if self.last_solve is None else now - self.last_solve
        if dt + 1e-9 < period:
            return self.targets
        self.last_solve = now
        nz = normals[:, 2]
        capacity = np.maximum(0., nz + c["friction_prior"] * np.sqrt(np.maximum(0., 1. - nz**2)))
        risk = np.array([reading.risk for reading in self.risk])
        cap = min(c["common_pad_cap_n"], soft_limit_n)
        retained = np.maximum(self.reference * c["retained_force_fraction"], self.reference - c["max_release_n"])
        pressure = float(np.clip((np.max(risk[active], initial=0.) - .45) / .30, 0., 1.))
        reserve = c["slip_reserve_n"] * pressure * confidence * (1. - risk) * np.minimum(capacity, 1.)
        started = perf_counter_ns()
        # Without opposition, the unilateral capacity is not a valid clamp certificate.
        self.allocation = self.allocator.solve(
            self.targets, measured, active, capacity if opposed and self.contact.valid else np.zeros(5),
            risk, confidence, np.full(5, cap), c["support_factor"] * settled_weight_n, dt,
            reference=self.reference, floor=retained + reserve)
        self.solve_us = (perf_counter_ns() - started) / 1000.
        self.targets = self.allocation.targets
        self.solve_count += 1
        if self.allocation.feasible:
            self.infeasible_since = None
        else:
            self.infeasible_count += 1
            if self.infeasible_since is None:
                self.infeasible_since = now
        return self.targets

    def infeasible(self, now):
        return (self.infeasible_since is not None
                and now - self.infeasible_since >= self.config["infeasible_dwell_s"])
