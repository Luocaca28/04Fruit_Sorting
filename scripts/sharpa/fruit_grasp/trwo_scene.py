"""Dual-rate wrench control and independent tactile reflex instrumentation."""

from dataclasses import replace
from time import perf_counter_ns

import numpy as np

from fruit_sorting.control.tactile_reflex import ReflexObservation, ReflexOptions, TactileReflex
from fruit_sorting.control.wrench_grasp_controller import WrenchGraspController
from fruit_sorting.sensing.contact_estimator import ContactEstimator, DIGITS
from grasp_roll_v2 import write_rows
from tactile_benchmark import BenchmarkScene
from wrench_grasp_scene import RoundWrench


REFLEX_PHASES = frozenset({"LIFT", "HOLD", "TRANSPORT", "RECOVERY"})


class ReflexWrenchController(WrenchGraspController):
    def __init__(self, settings):
        method = settings["method"]
        options = ReflexOptions(**settings["reflex"]["options"])
        self.reflex = TactileReflex(settings["allocation"]["friction_prior"], options,
                                   adaptive_reserve=method != "v3_no_reserve",
                                   coordinate=method != "v3_no_coord")
        super().__init__(settings["allocation"], settings["wrench"], method=method)
        self.final_target = None
        self.projection_us = 0.

    def command(self, now, starting_targets, settled_weight_n, soft_limit_n, *, acquire):
        baseline = super().command(now, starting_targets, settled_weight_n, soft_limit_n, acquire=acquire)
        projection_start = perf_counter_ns()
        if baseline is None or self.reflex.time is None:
            self.final_target = baseline
        else:
            self.final_target = self.reflex.command(baseline, min(soft_limit_n, self.config["common_pad_cap_n"]))
        self.projection_us = (perf_counter_ns() - projection_start) / 1000.
        return self.final_target

    def infeasible(self, now):
        # The inherited method is a recovery gate. A modeled residual by itself
        # can arise from a capped or stale LP. The fast state logs its own evidence.
        return self.reflex.loss_detected or (self.reflex.since_loss is not None and super().infeasible(now))

    def reset_commands(self):
        super().reset_commands()
        self.reflex.disarm()
        self.final_target = None


class RoundReflex(RoundWrench):
    def initialize_feedback(self):
        super().initialize_feedback()
        self.multifinger = ReflexWrenchController(self.multifinger_options)
        self.reflex_observer = None
        self.reflex_rows = []
        self.reflex_frame = None

    def sample_reflex(self, now):
        if self.reflex_observer is None:
            self.reflex_observer = ContactEstimator(self.model, self.fruit, (self.ball,), self.pad_index,
                                                    np.flatnonzero(self.hand), {self.table})
        frame = self.reflex_observer.update(self.data)
        self.reflex_frame = frame
        fingers = frame.fingers
        def values(name):
            return np.asarray([getattr(f, name) for f in fingers])
        observation = ReflexObservation(
            values("normal_force"), values("tangential_force"), values("tangential_speed"),
            values("confidence") * frame.valid, values("position_world"), values("normal_world"),
            self.wrench_center(), self.closing_room(), valid=frame.valid)
        control = self.multifinger
        control.reflex.observe(now, observation,
                               global_residual_severe=WrenchGraspController.infeasible(control, now))

    def grasp_command(self, u=None):
        ctrl = self.multifinger
        reflex = ctrl.reflex
        configuration = self.multifinger_options["reflex"]
        enabled = self.regulating and self.state in REFLEX_PHASES and ctrl.targets is not None
        if not enabled:
            if reflex.time is not None:
                reflex.disarm()
            return super().grasp_command(u)

        started = perf_counter_ns()
        now = float(self.data.time)
        period = configuration["period_s"]
        elapsed = period if reflex.time is None else now - reflex.time
        sampled = elapsed + 1e-9 >= period
        if sampled:
            self.sample_reflex(now)
        observation_us = (perf_counter_ns() - started) / 1000.

        before = self.progress.copy()
        command = super().grasp_command(u)
        feedback_start = perf_counter_ns()
        # During a reserve burst the fast pad force drives the same position servo.
        # Replace its close-rate request where needed, without adding a second force target.
        if self.reflex_frame.valid and np.any(reflex.delta_n > 1e-9):
            command = self.reflex_position_feedback(command, before)
        end = perf_counter_ns()
        if sampled:
            self.log_reflex(elapsed, observation_us + ctrl.projection_us + (end - feedback_start) / 1000.,
                            (end - started) / 1000.)
        return command

    def reflex_position_feedback(self, command, before):
        ctrl = self.multifinger
        reflex = ctrl.reflex
        config = self.multifinger_options["reflex"]
        settings = self.controller.settings
        raw = reflex.observation.normal_n
        error = ctrl.final_target - raw
        cap_n = min(self.controller.soft_pad_n, ctrl.config["common_pad_cap_n"])
        rise = np.asarray([finger.force_rate for finger in self.reflex_frame.fingers])
        fast_close = np.clip(config["position_gain"] * error, 0., config["position_close_rate"])
        eligible = ((reflex.delta_n > 1e-9) & reflex.effective & (error > settings.deadband_n)
                    & (rise <= self.options["contact"]["rise_limit_n_s"])
                    & (raw < cap_n) & (np.asarray(self.reading.raw_forces) < cap_n))
        # Respect the same stiffness guard as the normal force-to-position loop.
        stiff = np.asarray([p.confidence >= .5 and p.stiffness_n_m > 2500. for p in ctrl.contact_properties])
        fast_close[stiff] = np.minimum(fast_close[stiff], .018)
        increase = np.minimum(fast_close * self.dt, reflex.observation.room)
        requested = np.minimum(before + increase, settings.max_progress)
        request = np.where(eligible, np.maximum(requested, self.progress), self.progress)
        command = command + (request - self.progress) @ self.plan["dirs"]
        self.progress = request
        return np.clip(command, self.command_lo, self.hi[7:] - 2e-6)

    def log_reflex(self, interval, fast_us, command_us):
        ctrl = self.multifinger
        reflex = ctrl.reflex
        frame = self.reflex_frame
        row = dict(time_s=reflex.time, phase=self.state, reflex_state=reflex.state, valid=frame.valid,
                   fast_sample_interval_s=interval, fast_us=fast_us, full_step_us=command_us,
                   activation_count=reflex.activations, loss_detected=reflex.loss_detected,
                   effective_pads=int(reflex.effective.sum()), opposition=float(reflex.opposition.max()),
                   support_up_n=sum(f.force_world[2] for f, effective in zip(frame.fingers, reflex.effective)
                                    if effective),
                   reflex_peak_delta_n=float(reflex.delta_n.max()))
        for i, digit in enumerate(DIGITS):
            finger = frame.fingers[i]
            row.update({f"{digit}_{key}": value for key, value in dict(
                normal_n=finger.normal_force, tangent_n=finger.tangential_force,
                speed_m_s=finger.tangential_speed, confidence=finger.confidence,
                effective=bool(reflex.effective[i]), reflex_risk=reflex.risk[i],
                delta_n=reflex.delta_n[i], baseline_n=ctrl.targets[i], target_n=ctrl.final_target[i],
                closing_room=reflex.observation.room[i], utilization=reflex.utilization[i],
                quiet_utilization=reflex.quiet_utilization[i]).items()})
        self.reflex_rows.append(row)

    def carry_guard(self):
        if self.multifinger.reflex.loss_detected and self.state in {"LIFT", "HOLD", "TRANSPORT"}:
            self.recover_contact()
            return
        super().carry_guard()

    def support_at_risk(self):
        if self.state in REFLEX_PHASES and hasattr(self, "multifinger"):
            return self.multifinger.infeasible(float(self.data.time)) or BenchmarkScene.support_at_risk(self)
        return super().support_at_risk()

    def safe_exit(self, during_carry):
        if self.state in REFLEX_PHASES and self.trace and not self.table_has_load():
            self.regulating = False
            return "stopped unsupported motion at last bounded setpoints"
        return super().safe_exit(during_carry)

    def save_multifinger(self):
        super().save_multifinger()
        if self.reflex_rows:
            write_rows(self.folder / "reflex_state.csv", self.reflex_rows)


class WrenchWithoutUnloading(WrenchGraspController):
    def command(self, now, starting_targets, settled_weight_n, soft_limit_n, *, acquire):
        original = self.context
        if original is not None and original.phase == "PLACE":
            self.context = replace(original, phase="TRANSPORT")
        try:
            return super().command(now, starting_targets, settled_weight_n, soft_limit_n, acquire=acquire)
        finally:
            self.context = original


class RoundWrenchNoUnload(RoundWrench):
    def initialize_feedback(self):
        super().initialize_feedback()
        opt = self.multifinger_options
        method = "v2_no_peak" if opt["method"] == "v2_no_both" else "ours_v2"
        self.multifinger = WrenchWithoutUnloading(opt["allocation"], opt["wrench"], method=method)

    def limit_seating_load(self, before, command):
        return command
