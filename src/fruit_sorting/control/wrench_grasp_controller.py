"""Tactile support allocation for a position-actuated gripper."""

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from fruit_sorting.control.adaptive_grasp_controller import AdaptiveGraspController
from fruit_sorting.control.grasp_geometry import build_grasp_geometry
from fruit_sorting.control.wrench_allocator import WrenchAllocator


@dataclass(frozen=True)
class WrenchContext:
    center_m: np.ndarray
    table_n: float
    closing_room: np.ndarray
    phase: str


def measured_wrench(fingers, center, mu):
    entries = [(i, point) for i, finger in enumerate(fingers) if finger is not None for point in finger.points]
    if not entries:
        return np.zeros(6), None, 0., 0.
    digits, points = zip(*entries)
    geometry = build_grasp_geometry([p.position_world for p in points], [p.normal_world for p in points],
                                    digits, center)
    forces = np.array([p.force_world for p in points])
    torques = np.array([p.torque_world for p in points])
    local = np.einsum("nji,nj->ni", geometry.bases, forces)
    margin = geometry.friction_margin(local, mu).min()
    return geometry.world_wrench(forces, torques), float(margin), geometry.opposition, geometry.rotation_index(.04)


def support_goal(weight, table_n, phase):
    # Prior for airborne quasi-static support, transitioning to measured table load at placement.
    return np.array([0., 0., max(0., weight - table_n) if phase in {"SUPPORT_CHECK", "PLACE"} else weight, 0., 0., 0.])


class WrenchGraspController(AdaptiveGraspController):
    def __init__(self, config, wrench_options, *, method):
        super().__init__(config)
        self.options = wrench_options
        self.method = method
        weights = dict(wrench_options["optimizer"])
        if method == "v2_no_peak":
            weights["peak"] = 0.
        if method == "v2_no_wrench":
            weights.update(force_weight=0., torque_weight=0.)
        self.allocator = WrenchAllocator(**weights)
        self.context = None
        self.fallback_count = 0
        self.last_goal = None
        self.placement_reference = None
        self.placement_started = None

    def reset_commands(self):
        super().reset_commands()
        self.last_goal = None
        self.placement_reference = None
        self.placement_started = None

    def command(self, now, starting_targets, settled_weight_n, soft_limit_n, *, acquire):
        if self.context is None or settled_weight_n <= .3:
            return None
        c, opt = self.config, self.options
        confidence = np.array([f.confidence if f is not None else 0. for f in self.fingers])
        confidence *= np.exp(-self.missing_s / c["contact_loss_dwell_s"])
        active = (confidence >= opt["minimum_confidence"]) & (self.present_s >= c["contact_dwell_s"])
        period = opt["allocation_period_s"]
        dt = period if self.last_solve is None else now - self.last_solve
        if dt + 1e-9 < period:
            return self.targets
        if self.reference is None and not (acquire and self.contact.valid and active.sum() >= c["minimum_initial_pads"]):
            return None

        entries = [(i, p) for i, f in enumerate(self.fingers) if active[i] for p in f.points
                   if p.normal_force >= opt["point_floor_n"] and self.contact.valid]
        geometry = build_grasp_geometry([p.position_world for _, p in entries],
                                        [p.normal_world for _, p in entries], [i for i, _ in entries],
                                        self.context.center_m)
        active &= np.isin(np.arange(5), geometry.fingers)
        measured = np.array([f.normal_force if f is not None else 0. for f in self.fingers])
        if self.reference is None:
            if geometry.opposition < .30 or active.sum() < c["minimum_initial_pads"]:
                return None
            self.reference = np.where(active, measured, 0.)
            self.targets = np.asarray(starting_targets, dtype=float).copy()

        self.last_solve = now
        cap = min(c["common_pad_cap_n"], soft_limit_n)
        previous = np.minimum(self.targets, cap)
        risk = np.asarray([reading.risk for reading in self.risk])
        risk_pressure = np.clip((np.max(risk[active], initial=0.) - .50) / .30, 0., 1.)
        empirical_cap = self.reference + opt["quiet_headroom_n"] + risk_pressure * opt["risk_headroom_n"]
        close_utilization = np.clip(self.context.closing_room / opt["headroom_progress"], 0., 1.)
        slew_upper = previous + opt["slew_up_n_s"] * dt * close_utilization
        upper = np.where(active, np.minimum.reduce([np.full(5, cap), slew_upper,
                                                      np.maximum(empirical_cap, previous - opt["slew_down_n_s"] * dt)]), 0.)
        lower = np.where(active, np.maximum(0., previous - opt["slew_down_n_s"] * dt), 0.)
        goal = support_goal(settled_weight_n, self.context.table_n, self.context.phase)
        if self.context.phase == "PLACE":
            if self.placement_reference is None:
                self.placement_reference = np.minimum(previous, self.reference)
                self.placement_started = now
            unloaded = float(np.clip(self.context.table_n / settled_weight_n, 0., 1.))
            age_fraction = float(np.clip((now - self.placement_started) / opt["seat_ramp_s"], 0., 1.))
            relief = opt["seat_preload_relief_fraction"] * age_fraction * (1. - risk_pressure)
            trust = self.placement_reference * (1. - relief - opt["placed_relief_fraction"] * unloaded)
            upper = np.minimum(upper, np.maximum(trust + opt["quiet_headroom_n"] * (1. - unloaded),
                                                 previous - opt["slew_down_n_s"] * dt))
        else:
            trust = np.maximum(self.reference * opt["retained_force_fraction"], self.reference - opt["max_release_n"])
        lower = np.minimum(upper, np.maximum(lower, np.where(active, trust, 0.)))
        # Overload commands open at the next low-level step. The target stops increasing immediately.
        overloaded = measured > cap
        upper[overloaded] = np.minimum(upper[overloaded], previous[overloaded])
        lower = np.minimum(lower, upper)
        prior = c["friction_prior"] * (1. - opt["friction_reserve_fraction"]) * (1. - .15 * risk)
        prior *= .85 + .15 * confidence
        started = perf_counter_ns()
        self.allocation = self.allocator.solve(geometry, goal, prior[geometry.fingers], lower, upper,
                                                previous, settled_weight_n, opt["moment_arm_m"])
        self.solve_us = (perf_counter_ns() - started) / 1000.
        self.last_goal = goal
        self.last_center_m = self.context.center_m.copy()
        self.targets = self.allocation.targets
        self.solve_count += 1
        self.fallback_count += self.allocation.status == "fallback"
        self.infeasible_count += not self.allocation.balanced
        severe = (self.allocation.status == "fallback"
                  or (self.method != "v2_no_wrench"
                      and (self.allocation.force_residual_n > .45 * settled_weight_n
                           or self.allocation.torque_residual_nm > .60 * settled_weight_n * opt["moment_arm_m"])))
        if severe and self.context.phase != "PLACE":
            if self.infeasible_since is None:
                self.infeasible_since = now
        else:
            self.infeasible_since = None
        return self.targets
