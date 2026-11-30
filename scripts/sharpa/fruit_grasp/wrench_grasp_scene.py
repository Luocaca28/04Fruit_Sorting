"""Shared sensing, diagnostics and position-actuated V2 workbench adapters."""

import numpy as np

from fruit_sorting.control.wrench_grasp_controller import (
    WrenchContext, WrenchGraspController, measured_wrench, support_goal,
)
from grasp_roll_v2 import home_data, mujoco, write_rows
from multifinger_scene import RoundCollaborative, RoundRepaired
from wrench_challenges import scale_grasp_contacts


WRENCH_PHASES = {"SUPPORT_CHECK", "LIFT", "HOLD", "TRANSPORT", "RECOVERY", "PLACE"}


class WrenchDiagnostics:
    def configure_scene(self, plan):
        super().configure_scene(plan)
        path = self.folder / "grasp.xml"
        condition = self.multifinger_options.get("model_condition", {})
        if scale_grasp_contacts(path, self.model, (self.ball,), self.pad_ids, condition):
            self.model = mujoco.MjModel.from_xml_path(str(path))
            self.data = home_data(self.model)

    def initialize_feedback(self):
        super().initialize_feedback()
        self.wrench_rows = []
        self.wrist_to_center = None

    def visual_center(self):
        if hasattr(self, "measurement"):
            return np.asarray(self.measurement["center_world_m"])
        return np.asarray(self.observation.position)

    def wrench_center(self):
        rotation = self.data.site_xmat[self.wrist].reshape(3, 3)
        wrist = self.data.site_xpos[self.wrist]
        if self.wrist_to_center is None:
            self.wrist_to_center = rotation.T @ (self.visual_center() - wrist)
        return wrist + rotation @ self.wrist_to_center

    def closing_room(self):
        lo, hi = self.command_lo, self.hi[7:]
        command = self.data.ctrl[7:]
        dirs = self.plan["dirs"]
        positive = dirs > 1e-9
        negative = dirs < -1e-9
        travel = np.full_like(dirs, np.inf)
        np.divide(hi - command, dirs, out=travel, where=positive)
        np.divide(lo - command, dirs, out=travel, where=negative)
        # Actuator headroom bounds a change in synergy, with no assumed force-to-position inversion.
        maximum = self.controller.settings.max_progress if hasattr(self, "controller") else .24
        return np.maximum(0., np.minimum(travel.min(axis=1), maximum - self.progress))

    def observe_fingers(self, phase):
        before = self.last_contact_sample
        super().observe_fingers(phase)
        if before == self.last_contact_sample or phase not in WRENCH_PHASES:
            return
        current = self.last_contact_sample
        sample = self.multifinger_rows[-1]
        table = sample["table_normal_n"]
        weight = getattr(self, "initial_weight", self.settled_load)
        if weight <= .3:
            return
        control = self.multifinger
        center = self.wrench_center()
        if isinstance(control, WrenchGraspController):
            control.context = WrenchContext(center, table, self.closing_room(), phase)
        # Use the same visual reference and sensed support prior for every strategy.
        goal = support_goal(weight, table, phase)
        observed, margin, opposition, rotation = measured_wrench(
            control.contact.fingers, center, control.config["friction_prior"])
        error = observed - goal
        allocation = control.allocation if isinstance(control, WrenchGraspController) else None
        modeled = allocation.wrench if allocation else [None] * 6
        model_goal = control.last_goal if allocation else [None] * 6
        model_center = control.last_center_m if allocation else [None] * 3
        row = dict(time_s=current, phase=phase, valid=control.contact.valid, table_support_n=table,
                   estimated_weight_n=weight, opposition=opposition, rotation_index=rotation,
                   center_source="rgbd_wrist_anchor" if hasattr(self, "measurement") else "reset_provider_wrist_anchor",
                   allocation_time_s=control.last_solve if allocation else None,
                   observed_friction_margin_n=margin,
                   observed_force_residual_n=float(np.linalg.norm(error[:3])),
                   observed_torque_residual_nm=float(np.linalg.norm(error[3:])),
                   force_residual_n=allocation.force_residual_n if allocation else None,
                   torque_residual_nm=allocation.torque_residual_nm if allocation else None,
                   margin_n=allocation.minimum_margin_n if allocation else None,
                   status=allocation.status if allocation else "no_allocation",
                   peak_target_n=allocation.peak if allocation else None, solve_us=sample["solver_us"],
                   solve_count=control.solve_count, fallback_count=getattr(control, "fallback_count", 0))
        for key, vector in (("center_m", center), ("desired_force_n", goal[:3]),
                            ("observed_force_n", observed[:3]), ("observed_torque_nm", observed[3:]),
                            ("model_force_n", modeled[:3]), ("model_torque_nm", modeled[3:]),
                            ("model_goal_force_n", model_goal[:3]), ("model_goal_torque_nm", model_goal[3:]),
                            ("model_center_m", model_center)):
            self.log_vector(row, key, vector)
        self.wrench_rows.append(row)

    def save_multifinger(self):
        super().save_multifinger()
        write_rows(self.folder / "wrench_state.csv", self.wrench_rows)


class WrenchScene(WrenchDiagnostics):
    def initialize_feedback(self):
        super().initialize_feedback()
        opt = self.multifinger_options
        self.multifinger = WrenchGraspController(opt["allocation"], opt["wrench"], method=opt["method"])

    def placement_force_floor(self):
        parent = super().placement_force_floor()
        targets = self.multifinger.targets
        return np.minimum(parent, targets) if targets is not None else parent

    def limit_seating_load(self, before, command):
        opt = self.multifinger.options
        target = self.applied_targets
        weight = getattr(self, "initial_weight", self.settled_load)
        if (target is None or self.state != "PLACE" or not self.trace
                or self.trace[-1]["ball_table_normal_n"] < opt["seat_support_fraction"] * weight):
            return command
        raw = self.normal
        excess = raw - target - opt["seat_tracking_band_n"]
        opening = np.minimum(opt["seat_open_rate"], opt["seat_relief_gain"] * np.maximum(excess, 0.))
        request = np.where(excess > 0., np.minimum(self.progress, before - self.dt * opening), self.progress)
        minimum = self.controller.settings.min_progress if hasattr(self, "controller") else -.30
        request = np.maximum(request, minimum)
        limited = command + (request - self.progress) @ self.plan["dirs"]
        self.progress = request
        return limited


class RoundWrench(WrenchScene, RoundCollaborative):
    def grasp_command(self, u=None):
        before = self.progress.copy()
        command = super().grasp_command(u)
        if self.multifinger.targets is None:
            return command
        return self.limit_seating_load(before, command)


class RoundWrenchV1(WrenchDiagnostics, RoundCollaborative):
    pass


class RoundWrenchRepaired(WrenchDiagnostics, RoundRepaired):
    pass
