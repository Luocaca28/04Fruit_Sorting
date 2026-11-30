"""D tactile feedback on the existing B force loops and physical state machine."""

from collections import deque

import mujoco
import numpy as np
from scipy.optimize import linprog

from continuous_sorting import DIGITS, save_rows, write_json
from grasp_roll_v2 import ACTIVE_N, SUPPORT_TARGETS, ease


DEFAULT_CONTROL = {
    "force_slew_n_s": 12.0,
    "opposition_cosine": -0.40,
    "early_contact_cap_n": 0.52,
    "slip_warning_m": 0.0045,
    "slip_growth_m_s": 0.007,
    "friction_model_mu": 0.75,
    "target_headroom_n": 0.22,
    "nominal_capacity_fraction": 0.80,
    "load_adjustment_gain": 0.65,
    "transfer_speed_m_s": 0.005,
    "transfer_travel_cap_m": 0.0065,
    "transfer_timeout_s": 2.4,
    "transfer_dwell_s": 0.056,
    "free_table_ratio": 0.12,
    "hand_support_ratio": 0.78,
}


def bounded_rates(requested, normal, slew, slip_correction, opposed, soft_n, slew_limit,
                  early_contact_cap=.52):
    """Scale positive synergy increments; opening toward safety takes precedence."""
    rates = np.asarray(requested).copy()
    positive = rates > 0
    rise = np.maximum(slew, slew_limit)
    rates[positive] *= (slew_limit / rise)[positive]
    if not opposed:
        early = positive & (normal > early_contact_cap)
        rates[early] *= .35
    rates += slip_correction
    rates[normal > soft_n] = np.minimum(rates[normal > soft_n], -.16)
    return np.clip(rates, -.18, .17)


def choose_probe(prior):
    """Select the largest measured clearance shortfall on a reserved finger."""
    chosen = next((candidate for candidate in prior.get("candidates", ())
                   if candidate["id"] == prior.get("selected")), {})
    margins = prior.get("additional_preshape_margin_m", ())
    reserved = {digit for digit, margin in zip(DIGITS[1:], margins[1:]) if margin > 0}
    evidence = (row for row in chosen.get("preshape_gap_evidence", ())
                if row["digit"] in reserved and row["unmet_goal_m"] > 0)
    return dict(max(evidence, key=lambda row: row["unmet_goal_m"],
                    default={"digit": "pinky", "unmet_goal_m": 0.}))


def support_certificate(points, normals, center, mu, caps, requested_n=None):
    """Solve a faceted Coulomb support model from measured contact geometry."""
    valid = np.linalg.norm(normals, axis=1) > .5
    rays, fingers = [], []
    angles = np.arange(12) * (2 * np.pi / 12)
    for finger in np.flatnonzero(valid):
        normal = normals[finger]
        transverse = np.eye(3)[np.argmin(np.abs(normal))]
        transverse -= (normal @ transverse) * normal
        transverse /= np.linalg.norm(transverse)
        second = np.cross(normal, transverse)
        direction = normal + mu * (np.cos(angles)[:, None] * transverse + np.sin(angles)[:, None] * second)
        rays.extend(np.column_stack((direction, 20 * np.cross(points[finger] - center, direction))))
        fingers.extend([finger] * len(angles))
    if not rays:
        return dict(support_n=0., target_normal_n=None, message="No measured contact directions")
    matrix = np.asarray(rays).T
    membership = (np.arange(5)[:, None] == np.asarray(fingers)).astype(float)
    if requested_n is None:
        constrained = matrix[[0, 1, 3, 4, 5]]
        solution = linprog(-matrix[2], A_ub=membership, b_ub=caps, A_eq=constrained,
                           b_eq=np.zeros(5), bounds=(0, None), method="highs")
    else:
        # Penalize both squeeze and its concentration; keep a small positive floor on each loaded pad.
        objective = np.r_[np.ones(matrix.shape[1]), 2.]
        inequalities = np.vstack((np.c_[membership, np.zeros(5)],
                                  np.c_[-membership, np.zeros(5)],
                                  np.c_[membership, -np.ones(5)]))
        limits = np.r_[caps, -.29 * valid, np.zeros(5)]
        rhs = np.array([0., 0., requested_n, 0., 0., 0.])
        solution = linprog(objective, A_ub=inequalities, b_ub=limits,
                           A_eq=np.c_[matrix, np.zeros(6)], b_eq=rhs, bounds=(0, None), method="highs")
    if not solution.success:
        return dict(support_n=0., target_normal_n=None, message=solution.message)
    coefficients = solution.x[:matrix.shape[1]]
    return dict(support_n=float(matrix[2] @ coefficients), target_normal_n=(membership @ coefficients).tolist(),
                message=solution.message)


class AdaptiveControlMixin:
    """Keep B's safety guards and modify only commanded synergy rates and lift timing."""

    def initialize_feedback(self):
        super().initialize_feedback()
        overrides = getattr(self.episode, "adaptive", {}).get("control", {})
        self.adaptive_settings = {**DEFAULT_CONTROL, **overrides}
        self.adaptive_rows = []
        self.adaptive_normal_dirs = np.zeros((5, 3))
        self.adaptive_contact_points = np.zeros((5, 3))
        self.adaptive_opposition = 1.
        self.adaptive_opposed_count = 0
        self.adaptive_slew = np.zeros(5)
        self.adaptive_previous_force = np.zeros(5)
        self.adaptive_slip_history = deque(maxlen=max(2, round(.060 / self.dt)))
        self.adaptive_slip_growth = 0.
        self.adaptive_rates = np.zeros(5)
        self.adaptive_targets = None
        self.adaptive_capacity = {}
        self.adaptive_transfer = {}
        self.adaptive_mode = "inherited"
        self.adaptive_wrist_fraction = 0.
        self.adaptive_hand_force = 0.
        self.adaptive_table_force = 0.

    def update_measured_geometry(self):
        fruit_geoms = frozenset(getattr(self, "fruit_geom_ids", (self.ball,)))
        dirs = np.zeros((5, 3))
        sums = np.zeros(5)
        points = np.zeros((5, 3))
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            a, b = map(int, contact.geom)
            if b in fruit_geoms:
                finger, sign = self.pad_index.get(a), 1.
            elif a in fruit_geoms:
                finger, sign = self.pad_index.get(b), -1.
            else:
                continue
            if finger is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            force = max(0., wrench[0])
            if force > 0.:
                dirs[finger] += force * sign * contact.frame[:3]
                points[finger] += force * contact.pos
                sums[finger] += force
        norm = np.linalg.norm(dirs, axis=1)
        self.adaptive_normal_dirs[:] = dirs / np.maximum(norm[:, None], 1e-12)
        self.adaptive_contact_points[:] = points / np.maximum(sums[:, None], 1e-12)
        opposed = dirs[1:] @ dirs[0] / np.maximum(norm[0] * norm[1:], 1e-12)
        active = (sums[1:] > ACTIVE_N) & (sums[0] > ACTIVE_N)
        self.adaptive_opposition = float(np.min(opposed[active], initial=1.))
        self.adaptive_opposed_count = int(np.count_nonzero(
            active & (opposed <= self.adaptive_settings["opposition_cosine"])))

    def sample(self, phase):
        prior = len(self.trace)
        try:
            super().sample(phase)
        finally:
            if len(self.trace) > prior:
                self.record_adaptive_sample(phase)

    def record_adaptive_sample(self, phase):
        row = self.trace[-1]
        self.update_measured_geometry()
        rate = (self.normal - self.adaptive_previous_force) / self.dt
        self.adaptive_slew += self.dt / (.035 + self.dt) * (rate - self.adaptive_slew)
        self.adaptive_previous_force[:] = self.normal
        self.adaptive_hand_force = row["hand_vertical_support_n"]
        self.adaptive_table_force = row["ball_table_normal_n"]
        if phase in ("LIFT", "HOLD", "TRANSPORT", "PLACE") and hasattr(self, "lift_relative"):
            slip = float(np.linalg.norm(self.relative() - self.lift_relative))
            self.adaptive_slip_history.append((float(self.data.time), slip))
            previous_time, previous_slip = self.adaptive_slip_history[0]
            period = float(self.data.time) - previous_time
            if period > .012:
                self.adaptive_slip_growth = (slip - previous_slip) / period
        else:
            slip = 0.
            self.adaptive_slip_history.clear()
            self.adaptive_slip_growth = 0.
        record = dict(time_s=float(self.data.time), phase=phase, mode=self.adaptive_mode,
                      lift_command_fraction=self.adaptive_wrist_fraction if phase == "LIFT" else None,
                      table_support_n=float(self.adaptive_table_force),
                      hand_vertical_support_n=float(self.adaptive_hand_force),
                      settled_weight_n=float(self.initial_weight),
                      thumb_opposition_cosine=self.adaptive_opposition,
                      opposed_pad_count=self.adaptive_opposed_count,
                      active_count=int(row["tip_count"]), slip_mm=1000 * slip,
                      slip_growth_mm_s=1000 * self.adaptive_slip_growth)
        target = self.cfg["nominal_normal_n"]
        if self.adaptive_targets is not None and phase in ("LIFT", "HOLD", "TRANSPORT"):
            target = self.adaptive_targets
        if phase == "PLACE":
            target = np.maximum(target, SUPPORT_TARGETS)
        for finger, digit in enumerate(DIGITS):
            record.update({f"{digit}_normal_n": float(self.normal[finger]),
                           f"{digit}_slew_n_s": float(self.adaptive_slew[finger]),
                           f"{digit}_synergy_rate_s": float(self.adaptive_rates[finger]),
                           f"{digit}_base_reference_n": float(target[finger]),
                           f"{digit}_first_contact_s": float(self.first[finger])
                           if np.isfinite(self.first[finger]) else None})
        self.adaptive_rows.append(record)

    def adjust_load_distribution(self):
        c = self.adaptive_settings
        nominal = np.asarray(self.cfg["nominal_normal_n"])
        weight = self.initial_weight
        mu = c["friction_model_mu"]
        points, normals, center = self.adaptive_contact_points, self.adaptive_normal_dirs, self.contact_wrench_center()
        nominal_fit = support_certificate(points, normals, center, mu, nominal)
        cap = self.cfg["soft_force_n"] - c["target_headroom_n"]
        capped_fit = support_certificate(points, normals, center, mu, np.full(5, cap))
        self.adaptive_capacity = dict(nominal=nominal_fit, capped=capped_fit, weight_n=weight,
                                      friction_cone_mu=mu, per_pad_limit_n=cap,
                                      support_center_world_m=np.asarray(center).tolist(),
                                      measured_points_world_m=points.tolist(),
                                      measured_inward_normals_world=normals.tolist(),
                                      applied_targets_n=nominal.tolist())
        if nominal_fit["support_n"] >= c["nominal_capacity_fraction"] * weight:
            return
        reserve = support_certificate(points, normals, center, mu, np.full(5, cap), requested_n=1.03 * weight)
        self.adaptive_capacity["requested"] = reserve
        if reserve["target_normal_n"] is None:
            return
        fitted = np.asarray(reserve["target_normal_n"])
        # Increase useful support gradually via the original force-loop dynamics.
        # Preserve the established preload until the table-to-hand transfer is confirmed.
        self.adaptive_targets = np.minimum(cap, nominal + c["load_adjustment_gain"] * np.maximum(fitted - nominal, 0.))
        self.adaptive_capacity["applied_targets_n"] = self.adaptive_targets.tolist()

    def wrap_hand(self):
        c = self.adaptive_settings
        start = self.progress.copy()
        original_targets = self.cfg["nominal_normal_n"]
        if self.adaptive_targets is not None and self.state in ("LIFT", "HOLD", "TRANSPORT"):
            self.cfg["nominal_normal_n"] = self.adaptive_targets
        try:
            super().wrap_hand()
        finally:
            self.cfg["nominal_normal_n"] = original_targets
        proposed = (self.progress - start) / self.dt
        if self.state == "WRAP" and getattr(self, "adaptive_contact_progress", None) is not None:
            remaining = np.asarray(self.adaptive_contact_progress, dtype=float) - start
            pending = (self.normal <= ACTIVE_N) & ~np.isfinite(self.first)
            near_prediction = pending & (remaining >= 0.) & (remaining < .012) & (proposed > .025)
            proposed[near_prediction] = np.maximum(.025, .85 * proposed[near_prediction])
        opposed = bool(self.adaptive_opposed_count)
        correction = np.zeros(5)
        slip = self.adaptive_slip_history[-1][1] if self.adaptive_slip_history else 0.
        if (self.state in ("LIFT", "HOLD", "TRANSPORT") and opposed and slip > c["slip_warning_m"]
                and self.adaptive_slip_growth > c["slip_growth_m_s"]):
            # Favor contacts already contributing to support; keep headroom below the engineering limit.
            upward = self.contact_force_world[:, 2] > .04
            room = (self.normal < self.cfg["soft_force_n"] - c["target_headroom_n"])
            correction[upward & room & (proposed >= 0.) & (self.adaptive_slew < c["force_slew_n_s"])] = .012
        rates = bounded_rates(proposed, self.normal, self.adaptive_slew, correction, opposed,
                              self.cfg["soft_force_n"], c["force_slew_n_s"], c["early_contact_cap_n"])
        self.progress = np.clip(start + rates * self.dt, -.30, .24)
        self.adaptive_rates[:] = rates
        return self.hand_pose(self.progress) + ease((self.data.time - self.wrap_start) / .75) * self.spread

    def path(self, start, end, duration, hand, condition=None):
        if self.state != "LIFT":
            return super().path(start, end, duration, hand, condition)
        self.adjust_load_distribution()
        self.adaptive_lift(start, end, hand, condition)

    def adaptive_lift(self, start, end, hand, condition):
        c = self.adaptive_settings
        duration = self.args.lift_duration
        dz = float(end[2] - start[2])
        cap = c["transfer_travel_cap_m"] / dz
        step = c["transfer_speed_m_s"] * self.dt / dz
        onset = float(self.data.time)
        self.adaptive_transfer = dict(start_time_s=onset, full_hand_time_s=None,
                                      completed=False, hand_force_n=None, table_force_n=None)
        path_time = achieved = stable_time = 0.
        transferred = False
        while achieved < 1. - 1e-12:
            path_time = min(duration, path_time + self.dt)
            goal = float(ease(path_time / duration))
            if transferred:
                # Rejoin the nominal path without a position jump after a slowed initial transfer.
                next_progress = min(goal, achieved + max(step, 1.875 * self.dt / duration))
                self.adaptive_mode = "free_lift"
            else:
                loaded = np.count_nonzero(self.normal > ACTIVE_N) >= 4
                opposed = bool(self.adaptive_opposed_count)
                have_force = self.adaptive_hand_force >= c["hand_support_ratio"] * self.initial_weight
                table_free = self.adaptive_table_force <= c["free_table_ratio"] * self.initial_weight
                stable_time = stable_time + self.dt if (loaded and opposed and have_force and table_free) else 0.
                if stable_time >= c["transfer_dwell_s"]:
                    transferred = True
                    self.adaptive_transfer.update(full_hand_time_s=float(self.data.time),
                                                  hand_force_n=float(self.adaptive_hand_force),
                                                  table_force_n=float(self.adaptive_table_force))
                    self.note("adaptive_load_transfer", "Opposition and measured hand support sustained before free ascent")
                can_advance = (loaded and opposed and np.max(self.normal) < self.cfg["soft_force_n"])
                next_progress = min(goal, cap, achieved + step) if can_advance else achieved
                self.adaptive_mode = "transfer" if next_progress > achieved else "transfer_pause"
                if not transferred and self.data.time - onset >= c["transfer_timeout_s"]:
                    raise RuntimeError("Adaptive transfer exhausted: measured opposing hand support did not replace table load")
            achieved = next_progress
            self.adaptive_wrist_fraction = achieved
            self.tick(hand(achieved), start + (end - start) * achieved)
            if condition is not None:
                condition()
        self.adaptive_transfer["completed"] = True
        self.adaptive_transfer["end_time_s"] = float(self.data.time)
        self.adaptive_mode = "inherited"

    def save(self, error):
        save_rows(self.folder / "adaptive_control.csv", self.adaptive_rows)
        write_json(self.folder / "adaptive_control.json", dict(
            settings=self.adaptive_settings, static_wrench_proxy=self.adaptive_capacity,
            lift_transfer=self.adaptive_transfer, rows=len(self.adaptive_rows),
            final_error=error or None,
        ))
        return super().save(error)
