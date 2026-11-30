"""Instrumentation and position-feedback adapter for the paired workbenches."""

import json

import numpy as np

from fruit_sorting.control.adaptive_grasp_controller import AdaptiveGraspController
from fruit_sorting.sensing.contact_estimator import ContactEstimator, DIGITS
from grasp_roll_v2 import ease, write_rows
from tactile_benchmark import BenchmarkScene, GraspFault
from tactile_v2_scene import TactileV2Scene


class InstrumentedContacts:
    def initialize_feedback(self):
        super().initialize_feedback()
        spec = self.multifinger_options
        self.contact_observer = None
        self.multifinger = AdaptiveGraspController(spec["allocation"])
        self.multifinger_rows = []
        self.point_rows = []
        self.settled_load = 0.
        self.last_contact_sample = None
        self.grasp_relative = None
        self.rotation_reference = None
        self.disturbance_origin = None
        self.pulse_active = False
        self.pulse_start_time = None
        self.pulse_end_time = None
        self.applied_targets = None

    def step(self, phase, target):
        # External instrumentation, shared across strategies and invisible to controllers.
        pulse = self.multifinger_options["disturbance"]
        if not pulse or phase != pulse["during"]:
            return super().step(phase, target)
        if self.disturbance_origin is None:
            self.disturbance_origin = self.data.time
        elapsed = self.data.time - self.disturbance_origin
        self.pulse_active = pulse["after_s"] <= elapsed + 1e-9 < pulse["after_s"] + pulse["duration_s"]
        if self.pulse_active:
            self.pulse_start_time = self.data.time if self.pulse_start_time is None else self.pulse_start_time
            self.pulse_end_time = self.data.time + self.dt
        self.data.xfrc_applied[self.fruit, :3] = pulse["force_world_n"] if self.pulse_active else 0.
        try:
            return super().step(phase, target)
        finally:
            self.data.xfrc_applied[self.fruit, :3] = 0.
            self.pulse_active = False

    def sample(self, phase):
        try:
            return super().sample(phase)
        finally:
            if getattr(self, "scene_ready", False) and self.trace and self.trace[-1]["time_s"] == self.data.time:
                self.observe_fingers(phase)

    def observe_fingers(self, phase):
        now = float(self.data.time)
        period = self.multifinger.config["sample_period_s"]
        dt = period if self.last_contact_sample is None else now - self.last_contact_sample
        if dt + 1e-9 < period:
            return
        self.last_contact_sample = now
        if self.contact_observer is None:
            fruit_geoms = getattr(self, "fruit_geom_ids", (self.ball,))
            self.contact_observer = ContactEstimator(self.model, self.fruit, fruit_geoms, self.pad_index,
                                                     np.flatnonzero(self.hand), {self.table})
        last = self.trace[-1]
        frame = self.contact_observer.update(self.data)
        self.multifinger.observe(frame, dt, phase in {"PROBE", "WRAP", "CONTACT", "FORCE_ADJUST"})
        if (phase in {"APPROACH", "OPEN_APPROACH", "ALIGN_ABOVE"} and last["sphere_speed_m_s"] < .005
                and last["ball_table_normal_n"] > .3 and not frame.counts["pad_fruit"]):
            self.settled_load += min(1., dt / .10) * (last["ball_table_normal_n"] - self.settled_load)
        wrist = self.data.site_xmat[self.wrist].reshape(3, 3)
        fruit = self.data.xmat[self.fruit].reshape(3, 3)
        relative_rotation = wrist.T @ fruit
        relative_position = self.relative()
        if phase in {"SUPPORT_CHECK", "LIFT"} and self.grasp_relative is None:
            self.grasp_relative = relative_position.copy()
            self.rotation_reference = relative_rotation.copy()
        shift = rotation = None
        if self.grasp_relative is not None:
            shift = 1000. * float(np.linalg.norm(relative_position - self.grasp_relative))
            cosine = (np.trace(self.rotation_reference.T @ relative_rotation) - 1.) / 2.
            rotation = float(np.degrees(np.arccos(np.clip(cosine, -1., 1.))))
        contacts = frame.fingers
        ctrl = self.multifinger
        target = self.applied_targets if phase in {"CONTACT", "FORCE_ADJUST", "WRAP", "GRASP_STABLE",
                                                   "SUPPORT_CHECK", "LIFT", "HOLD", "TRANSPORT", "PLACE",
                                                   "RECOVERY"} else None
        row = dict(time_s=now, phase=phase, valid=frame.valid, sample_interval_s=dt,
                   effective_fingers=sum(f.normal_force >= ctrl.config["active_n"] for f in contacts),
                   stability_index=1. - max(r.risk for r in ctrl.risk), disturbance_active=self.pulse_active,
                   self_contact_normal_n=last["hand_self_normal_n"], table_normal_n=last["ball_table_normal_n"],
                   clearance_mm=last["ball_clearance_mm"], relative_displacement_mm=shift,
                   relative_rotation_deg=rotation, target_total_n=None if target is None else float(sum(target)),
                   settled_weight_n=self.settled_load, solve_count=ctrl.solve_count,
                   infeasible_count=ctrl.infeasible_count, **frame.counts)
        row["solver_us"] = ctrl.solve_us
        ctrl.solve_us = None  # Log one timing per solve, not one timing per sample.
        row["solver_status"] = ctrl.allocation.status if ctrl.allocation and target is not None else None
        self.log_vector(row, "fruit_wrist_m", relative_position)
        self.log_vector(row, "net_force_n", sum(f.force_world for f in contacts))
        self.log_vector(row, "net_torque_nm", sum(f.torque_world for f in contacts))
        loads = np.array([f.normal_force for f in contacts])
        row["normal_total_n"] = float(loads.sum())
        row["force_concentration"] = float(max(loads) / loads.sum()) if loads.sum() > .1 else None
        for i, (finger, prop, slip) in enumerate(zip(contacts, ctrl.contact_properties, ctrl.risk)):
            digit = finger.finger_id
            fields = dict(normal_n=finger.normal_force, tangent_n=finger.tangential_force,
                          force_rate_n_s=finger.force_rate, tangent_rate_n_s=finger.tangent_rate,
                          duration_s=finger.contact_duration, contacts=finger.contact_count,
                          confidence=finger.confidence, closing_m_s=finger.closing_speed,
                          sliding_m_s=finger.tangential_speed, slip_risk=slip.risk,
                          slip_warning=slip.warning, contact_lost=slip.contact_lost,
                          friction_utilization=slip.utilization, stiffness_n_m=prop.stiffness_n_m,
                          stiffness_confidence=prop.confidence, compression_m=prop.compression_m,
                          target_n=None if target is None else float(target[i]))
            for key, vec in (("point_world_m", finger.position_world), ("point_fruit_m", finger.position_fruit),
                             ("normal_world", finger.normal_world), ("normal_fruit", finger.normal_fruit),
                             ("relative_v_m_s", finger.relative_velocity)):
                self.log_vector(fields, key, vec if finger.in_contact else [None] * 3)
            for key, values in (("joint_rad", finger.joint_position), ("joint_rad_s", finger.joint_velocity),
                                ("cmd_rad", finger.command)):
                fields[key] = " ".join(f"{value:.7g}" for value in values)
            row.update({f"{digit}_{key}": value for key, value in fields.items()})
            for point in finger.points:
                point_row = dict(time_s=now, phase=phase, finger=digit, pad_geom=point.pad_geom,
                                 fruit_geom=point.fruit_geom, normal_n=point.normal_force,
                                 tangent_n=point.tangential_force)
                for key, vec in (("world_m", point.position_world), ("fruit_m", point.position_fruit),
                                 ("normal_world", point.normal_world), ("force_world_n", point.force_world),
                                 ("torque_contact_nm", point.torque_world),
                                 ("relative_v_m_s", point.relative_velocity)):
                    self.log_vector(point_row, key, vec)
                self.point_rows.append(point_row)
        self.multifinger_rows.append(row)

    @staticmethod
    def log_vector(row, key, values):
        row.update({f"{key}_{axis}": value for axis, value in zip("xyz", values)})

    def save_multifinger(self):
        if self.contact_observer is None:
            return
        write_rows(self.folder / "five_finger_state.csv", self.multifinger_rows)
        write_rows(self.folder / "fruit_pad_points.csv", self.point_rows)
        observation = self.contact_observer
        joints = {d: [self.model.actuator(a).name for _, _, a in group]
                  for d, group in zip(DIGITS, observation.joints)}
        payload = dict(joint_names=joints, dt_s=self.dt, disturbance_start_s=self.pulse_start_time,
                       disturbance_end_s=self.pulse_end_time,
                       geom_names={i: self.model.geom(i).name
                                   for i in set(observation.pads) | observation.fruit_geoms})
        (self.folder / "five_finger_schema.json").write_text(json.dumps(payload, indent=2) + "\n")


class RoundOriginal(InstrumentedContacts, BenchmarkScene):
    @property
    def multifinger_options(self):
        return self.protocol["multifinger"]

    def grasp_command(self, u=None):
        self.applied_targets = self.controller.targets if self.regulating else None
        return super().grasp_command(u)


class RoundRepaired(RoundOriginal, TactileV2Scene):
    def grasp_command(self, u=None):
        command = super().grasp_command(u)
        self.applied_targets = self.instant_target if self.instant_target is not None else self.applied_targets
        return command


class RoundCollaborative(RoundRepaired):
    def close(self):
        self.multifinger.reset_commands()
        return super().close()

    def grasp_command(self, u=None):
        ctrl = self.multifinger
        if (not self.regulating or self.state not in {"FORCE_ADJUST", "SUPPORT_CHECK", "LIFT", "HOLD",
                                                      "TRANSPORT", "PLACE", "RECOVERY"}
                or not hasattr(ctrl, "contact")):
            return super().grasp_command(u)
        c = self.options["contact"]
        initial = self.instant_target if self.instant_target is not None else self.controller.targets
        # Let the low-speed repaired preload establish all contacts before redistribution.
        current = self.data.time
        acquire = self.state in {"LIFT", "HOLD", "TRANSPORT"}
        target = ctrl.command(current, initial, self.settled_load, self.controller.soft_pad_n, acquire=acquire)
        if target is None:
            return super().grasp_command(u)
        if self.state == "FORCE_ADJUST" and ctrl.infeasible(current):
            raise GraspFault("insufficient_force_timeout")
        settings = self.controller.settings
        raw = np.array([finger.normal_force for finger in ctrl.contact.fingers])
        load = np.asarray(self.reading.filtered_forces)
        error = target - load
        rate = np.clip(settings.kp * error, -settings.open_rate, settings.close_rate)
        rate[np.abs(error) <= settings.deadband_n] = 0.
        # An unassigned pad may seek gently in the closing phase only.
        missing = (target <= 0.) | (raw < .04)
        rate[missing] = np.minimum(rate[missing], 0.)
        if self.state == "RECOVERY" and not ctrl.infeasible(current) and np.count_nonzero(raw >= .15) >= 3:
            rate[(target <= 0.) & (raw < .04)] = .012
        if self.state == "FORCE_ADJUST":
            rate = np.minimum(rate, c["contact_close_rate"])
        for i, (finger, prop) in enumerate(zip(ctrl.contact.fingers, ctrl.contact_properties)):
            if finger.force_rate > c["rise_limit_n_s"]:
                rate[i] = min(rate[i], 0.)
            elif prop.confidence >= .5 and prop.stiffness_n_m > 2500.:
                rate[i] = min(rate[i], .018)
        safety_load = np.maximum(raw, np.asarray(self.reading.raw_forces))
        rate[safety_load > min(self.controller.soft_pad_n, ctrl.config["common_pad_cap_n"])] = -settings.open_rate
        self.progress = np.clip(self.progress + self.dt * rate, settings.min_progress, settings.max_progress)
        self.applied_targets = target
        self.instant_target = target
        spread = ease((current - self.close_started) / self.phases["spread_ramp_s"]) * self.spread
        return self.hand_pose(self.progress) + spread

    def ready_force(self):
        target = self.multifinger.targets
        if target is None:
            return super().ready_force()
        c, r = self.phases, self.reading
        pads = np.count_nonzero(np.asarray(r.filtered_forces) >= c["loaded_pad_threshold_n"])
        required = c["force_ready_fraction"] * target.sum()
        return bool(r.bilateral_contact and r.total_force >= required and pads >= c["minimum_loaded_pads"]
                    and not r.imbalanced and not self.multifinger.infeasible(self.data.time))

    def support_at_risk(self):
        if super().support_at_risk():
            return True
        return hasattr(self, "multifinger") and self.multifinger.infeasible(self.data.time)
