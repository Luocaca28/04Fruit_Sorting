"""Apply the frozen V3 controller to the scanned-mango position actuators."""

from time import perf_counter_ns

import numpy as np

from continuous_sorting import write_json
from fruit_sorting.control.tactile_reflex import ReflexObservation
from fruit_sorting.control.wrench_grasp_controller import WrenchGraspController
from fruit_sorting.sensing.contact_estimator import ContactEstimator, DIGITS
from grasp_roll_v2 import write_rows
from trwo_scene import REFLEX_PHASES, ReflexWrenchController


def bounded_mango_progress(before, current, *, dt, error_n, reserve_n, effective, raw_n,
                           force_slew, room, cap_n, slew_limit, gain, close_rate):
    """Replace a positive close-rate request within the mango controller's limits."""
    eligible = (effective & (reserve_n > 1e-9) & (error_n > 0.) & (raw_n < cap_n)
                & (force_slew <= slew_limit) & (current >= before))
    advance = np.minimum(dt * np.clip(gain * error_n, 0., close_rate), room)
    requested = np.minimum(before + advance, .24)
    return np.where(eligible, np.maximum(requested, current), current)


class MangoReflexWrenchController(ReflexWrenchController):
    def __init__(self, settings, *, free_table_ratio):
        super().__init__(settings)
        self.free_table_ratio = free_table_ratio
        self.lift_support_confirmed = False

    def command(self, now, starting_targets, settled_weight_n, soft_limit_n, *, acquire):
        context = self.context
        # The existing mango transfer gate must remain in charge of load
        # establishment. Once the table has unloaded, a free LIFT or HOLD can
        # acquire the same V3 reference as TRANSPORT.
        unloaded = (context is not None and (context.phase == "HOLD" or
                    (context.phase == "LIFT" and self.lift_support_confirmed))
                    and context.table_n <= self.free_table_ratio * settled_weight_n)
        return super().command(now, starting_targets, settled_weight_n, soft_limit_n,
                               acquire=acquire or unloaded)


class MangoReflexControl:
    """Place before the existing V2 mango grasp class in the method order."""

    def initialize_feedback(self):
        super().initialize_feedback()
        if not isinstance(self.multifinger, WrenchGraspController):
            raise RuntimeError("Mango V3 control requires the V2 wrench and contact scene")
        self.multifinger = MangoReflexWrenchController(
            {**self.multifinger_options, "method": "ours_v3"},
            free_table_ratio=self.adaptive_settings["free_table_ratio"])
        self.mango_reflex_observer = None
        self.mango_reflex_frame = None
        self.mango_reflex_rows = []

    def sample_mango_reflex(self, now):
        ctrl = self.multifinger
        if self.mango_reflex_observer is None:
            self.mango_reflex_observer = ContactEstimator(
                self.model, self.fruit, self.fruit_geom_ids, self.pad_index,
                np.flatnonzero(self.hand), {self.table})
        frame = self.mango_reflex_observer.update(self.data)
        self.mango_reflex_frame = frame

        def values(name):
            return np.asarray([getattr(finger, name) for finger in frame.fingers])

        sensed = ReflexObservation(
            values("normal_force"), values("tangential_force"), values("tangential_speed"),
            values("confidence") * frame.valid, values("position_world"), values("normal_world"),
            self.wrench_center(), self.closing_room(), valid=frame.valid)
        ctrl.reflex.observe(now, sensed, global_residual_severe=WrenchGraspController.infeasible(ctrl, now))

    def wrap_hand(self):
        ctrl = self.multifinger
        reflex = ctrl.reflex
        ctrl.lift_support_confirmed = self.adaptive_transfer.get("full_hand_time_s") is not None
        if self.state not in REFLEX_PHASES or ctrl.targets is None:
            if reflex.time is not None:
                reflex.disarm()
            return super().wrap_hand()

        config = self.multifinger_options["reflex"]
        started = perf_counter_ns()
        now, period = float(self.data.time), config["period_s"]
        elapsed = period if reflex.time is None else now - reflex.time
        sampled = elapsed + 1e-9 >= period
        if sampled:
            self.sample_mango_reflex(now)
        observation_us = (perf_counter_ns() - started) / 1000.
        before = self.progress.copy()
        command = super().wrap_hand()
        correction_started = perf_counter_ns()
        if self.mango_reflex_frame.valid and ctrl.final_target is not None and np.any(reflex.delta_n > 1e-9):
            command = self.mango_reflex_position(command, before, config)
        finished = perf_counter_ns()
        if sampled:
            fast_us = observation_us + ctrl.projection_us + (finished - correction_started) / 1000.
            self.log_mango_reflex(elapsed, fast_us, (finished - started) / 1000.)
        return command

    def mango_reflex_position(self, command, before, config):
        ctrl = self.multifinger
        reflex = ctrl.reflex
        raw = reflex.observation.normal_n
        rate = np.maximum(self.adaptive_slew,
                          [finger.force_rate for finger in self.mango_reflex_frame.fingers])
        cap = min(ctrl.config["common_pad_cap_n"], self.cfg["soft_force_n"])
        corrected = bounded_mango_progress(
            before, self.progress, dt=self.dt, error_n=ctrl.final_target - raw, reserve_n=reflex.delta_n,
            effective=reflex.effective & (self.normal >= .04),
            raw_n=np.maximum(raw, self.normal), force_slew=rate,
            room=reflex.observation.room, cap_n=cap, slew_limit=self.adaptive_settings["force_slew_n_s"],
            gain=config["position_gain"], close_rate=min(.17, config["position_close_rate"]))
        increment = corrected - self.progress
        self.progress = corrected
        return np.clip(command + increment @ self.plan["dirs"], self.command_lo, self.hi[7:] - 2e-6)

    def log_mango_reflex(self, interval, fast_us, full_us):
        ctrl, frame = self.multifinger, self.mango_reflex_frame
        reflex = ctrl.reflex
        row = dict(time_s=reflex.time, phase=self.state, reflex_state=reflex.state, valid=frame.valid,
                   fast_sample_interval_s=interval, fast_us=fast_us, full_step_us=full_us,
                   activation_count=reflex.activations, loss_detected=reflex.loss_detected,
                   effective_pads=int(reflex.effective.sum()), opposition=float(reflex.opposition.max()),
                   support_up_n=float(sum(finger.force_world[2] for i, finger in enumerate(frame.fingers)
                                          if reflex.effective[i])),
                   reflex_peak_delta_n=float(reflex.delta_n.max()), slow_solve_count=ctrl.solve_count)
        for i, digit in enumerate(DIGITS):
            finger = frame.fingers[i]
            row.update({f"{digit}_{key}": value for key, value in dict(
                normal_n=finger.normal_force, tangent_n=finger.tangential_force,
                speed_m_s=finger.tangential_speed, confidence=finger.confidence,
                effective=bool(reflex.effective[i]), reflex_risk=reflex.risk[i],
                delta_n=reflex.delta_n[i], baseline_n=ctrl.targets[i], target_n=ctrl.final_target[i],
                closing_room=reflex.observation.room[i]).items()})
        self.mango_reflex_rows.append(row)

    def save(self, error):
        ctrl = self.multifinger
        config = self.multifinger_options["reflex"]
        write_rows(self.folder / "reflex_state.csv", self.mango_reflex_rows)
        write_json(self.folder / "mango_control.json", dict(
            strategy="ours_v3", fast_samples=len(self.mango_reflex_rows),
            fast_period_s=config["period_s"], slow_period_s=ctrl.options["allocation_period_s"],
            slow_solves=ctrl.solve_count, slow_relaxed_or_fallback_solves=ctrl.infeasible_count,
            slow_fallback_solves=ctrl.fallback_count, reflex_activations=ctrl.reflex.activations,
            reached_v3_control=bool(self.mango_reflex_rows and ctrl.solve_count),
            first_fast_sample_s=self.mango_reflex_rows[0]["time_s"] if self.mango_reflex_rows else None,
            first_fast_phase=self.mango_reflex_rows[0]["phase"] if self.mango_reflex_rows else None))
        return super().save(error)
