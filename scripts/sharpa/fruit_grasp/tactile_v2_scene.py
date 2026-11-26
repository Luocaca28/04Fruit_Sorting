"""Opt-in grasp refinements on the V1 approach, carry and release."""

from dataclasses import replace

import numpy as np

from fruit_sorting.control.adaptive_force import ForceController
from fruit_sorting.control.tactile_v2 import geometry_fraction, ramp_targets, support_confirmed
from grasp_roll_v2 import DIGITS, ease, mujoco
from tactile_benchmark import BenchmarkScene, GraspFault


class TactileV2Scene(BenchmarkScene):
    def __init__(self, plan, folder, cfg, protocol, fruit, mode, xy, provider=None):
        self.options = protocol["v2_options"]
        self.modules = frozenset(protocol["v2_modules"])
        self.contact_start = None
        self.previous_load = None
        self.instant_target = None
        self.probe_active = False
        super().__init__(plan, folder, cfg, protocol, fruit, mode, xy, provider)
        if "contact" in self.modules:
            c = self.options["contact"]
            settings = replace(self.controller.settings, seek_rate=c["seek_rate"], one_side_rate=c["one_side_rate"])
            self.controller = ForceController(settings, self.controller.targets, soft_pad_n=self.controller.soft_pad_n)

    def select_preshape(self, radius):
        progress, regions = super().select_preshape(radius)
        if "preshape" not in self.modules:
            return progress, regions
        c = self.options["preshape"]
        scale = geometry_fraction(self.target.axes_m, c["full_flatness"])
        if scale == 0:
            return progress, regions
        model, frame = self.planning_model, self.scratch

        def pose(candidate):
            frame.qpos[7:29] = np.clip(self.hand_pose(candidate), self.command_lo, self.hi[7:])
            mujoco.mj_kinematics(model, frame)

        pose(progress)
        gaps = self.pose_gaps(frame, self.pad_ids)
        adjusted = progress.copy()
        for i, pad in enumerate(self.pad_ids):
            reserve = scale * c["extra_pad_clearance_m"][i]
            if reserve == 0:
                continue
            left = max(self.controller.settings.min_progress, progress[i] - c["maximum_opening_progress"])
            right = progress[i]
            for _ in range(10):
                adjusted[i] = (left + right)/2
                pose(adjusted)
                if mujoco.mj_geomDistance(model, frame, pad, self.ball, .12, None) < gaps[i] + reserve:
                    right = adjusted[i]
                else:
                    left = adjusted[i]
            adjusted[i] = left
        # Run the compiled collision pipeline at the same staggered preshape
        # interpolation used by the controller. Do not change collision masks.
        hand_pose = self.hand_pose(adjusted)
        for t in np.linspace(0., 1., c["sweep_samples"]):
            frame.qpos[7:29] = np.clip(self.open_hand + self.shape_fraction(t) * (hand_pose - self.open_hand),
                                       self.command_lo, self.hi[7:])
            mujoco.mj_forward(model, frame)
            if any(pair.dist < 0 and all(self.hand[i] for i in pair.geom) for pair in frame.contact):
                raise RuntimeError("Shape-adaptive preshape intersects adjacent hand collision geometry")
        pose(adjusted)
        for digit, pad in zip(DIGITS, self.pad_ids):
            segment = np.zeros(6)
            mujoco.mj_geomDistance(model, frame, pad, self.ball, .12, segment)
            regions[digit] = (segment[3:] - frame.geom_xpos[self.ball]).tolist()
        return adjusted, regions

    def close(self):
        self.contact_start = None
        self.previous_load = None
        self.instant_target = None
        super().close()

    def grasp_command(self, u=None):
        if "contact" not in self.modules or self.state not in {"CONTACT", "FORCE_ADJUST"}:
            self.instant_target = None
            return super().grasp_command(u)
        c, ctrl = self.options["contact"], self.controller
        load = np.asarray(self.reading.filtered_forces)
        raw = np.asarray(self.reading.raw_forces)
        before = self.progress.copy()
        goal = ctrl.update(before, load, False, raw, self.dt)
        target = np.full_like(raw, ctrl.settings.seek_load_n)
        if self.regulating:
            if self.contact_start is None:
                self.contact_start = self.data.time
            target = ramp_targets(ctrl.targets, ctrl.settings.seek_load_n,
                                  self.data.time - self.contact_start, c["load_ramp_s"])
            error = target - load
            rate = np.clip(ctrl.settings.kp * error, -ctrl.settings.open_rate, ctrl.settings.close_rate)
            rate[np.abs(error) <= ctrl.settings.deadband_n] = 0.
        else:
            rate = (goal - before) / self.dt
        rate = np.where(raw >= c["onset_n"], np.minimum(rate, c["contact_close_rate"]), rate)
        if self.previous_load is not None:
            rise = (load - self.previous_load) / self.dt
            rate = np.where(rise > c["rise_limit_n_s"], np.minimum(rate, 0.), rate)
        self.previous_load = load
        rate[raw > ctrl.soft_pad_n] = -ctrl.settings.open_rate
        self.progress = np.clip(before + self.dt * rate, ctrl.settings.min_progress, ctrl.settings.max_progress)
        self.instant_target = target
        spread = ease((self.data.time - self.close_started) / self.phases["spread_ramp_s"]) * self.spread
        return self.hand_pose(self.progress) + spread

    def record_tactile(self, phase):
        super().record_tactile(phase)
        row = self.trace[-1]
        target = self.instant_target
        if target is None and self.regulating:
            target = self.controller.targets
        if target is not None:
            row["target_total_n"] = float(target.sum())
        for i, digit in enumerate(DIGITS):
            row[f"v2_target_{digit}_n"] = None if target is None else float(target[i])
        row["v2_hand_support_n"] = float(self.contact_force_world[:, 2].sum())

    def confirm_support(self):
        if "support" not in self.modules:
            return super().confirm_support()
        self.probe_active = True
        try:
            return self.probe_lift()
        except GraspFault as err:
            if self.probe_active:
                # Prevent the ordinary ground-level regrasp from opening a
                # potentially suspended object at the interrupted probe pose.
                raise GraspFault(f"probe_interrupted: {err}") from err
            raise

    def probe_lift(self):
        c = self.options["support"]
        probe = np.array([0., 0., c["probe_lift_m"]])
        self.stage("SUPPORT_CHECK", "Probe lift to verify tactile opposition and hand-to-table load transfer")
        self.path(np.zeros(3), probe, c["probe_s"], self.grasp_command)
        self.check_wrist(probe)
        try:
            self.await_event(c["timeout_s"], c["dwell_s"], self.grasp_command,
                             self.support_observed, "opposed fingertip support and table unloading")
        except RuntimeError as err:
            if type(err) is not RuntimeError or "timed out" not in str(err):
                raise
            self.stage("SUPPORT_LOWER", "Probe support insufficient; lower to the original grasp height")
            held = self.data.ctrl[7:].copy()
            self.path(probe, np.zeros(3), c["retract_s"], lambda _: held)
            self.await_event(self.phases["release_timeout_s"], c["dwell_s"], lambda: held,
                             self.table_has_load, "workbench support before regrasp")
            self.probe_active = False
            raise GraspFault("support_not_verified") from err
        self.probe_active = False
        self.note("support_confirmed", "Table unloaded with sustained opposed upward fingertip support")
        return probe

    def safe_exit(self, during_carry):
        if self.probe_active and (self.reading.invalid_sample or not self.table_has_load()):
            self.regulating = False
            return "interrupted probe; stopped simulation at bounded targets"
        return super().safe_exit(during_carry)

    def support_observed(self):
        return self.ready_force() and support_confirmed(
            self.contact_force_world, self.trace[-1]["ball_table_normal_n"], self.support_weight(), self.options["support"])
