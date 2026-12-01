"""Joint closure, predicted wrench ranking and tactile verification for GWGP."""

from dataclasses import asdict

import mujoco
import numpy as np

from adaptive_planner import _set_scratch
from fruit_sorting.control.wrench_grasp_controller import measured_wrench, support_goal
from fruit_sorting.planning.gwgp import CandidateContact, GraspCandidate, score_candidate
from fruit_sorting.sensing.contact_estimator import DIGITS
from grasp_roll_v2 import PROBE, write_rows
from single_scan_scene import write_json
from trwo_mango_regrasp import (
    MAX_RESEAT_M, MIN_SETTLED_RATIO, RELEASE_MIN_RATIO, PhysicalRegrasp, RegraspStop,
    table_support_confirmed,
)


class JointPlanning:
    def extend_candidates(self, options, surface):
        # Nearby corrections to the calibrated and raised anchors share one rule
        # for every RGB-D fruit. The measured major axis defines lateral offsets.
        anchors = {name: (bias, np.asarray(angles), thumb) for name, bias, angles, thumb in options}
        extensions = []
        for name, lateral, raised, tilt, yaw in (
                ("neutral_left", -.003, .005, 4., -3.), ("neutral_right", .003, .005, 4., 3.),
                ("raised_neutral", 0., .004, 2., 5.), ("raised_back", -.004, .006, -2., 1.)):
            anchor = "calibrated_prior" if name.startswith("neutral") else "raised_opposition"
            if anchor in anchors:
                bias, angles, thumb = anchors[anchor]
                offset = np.r_[lateral * surface.direction, raised]
                extensions.append((name, bias + offset, (angles + [tilt, 0., yaw]).tolist(), thumb))
        recovery = self.episode.multifinger_options["gwgp"].get("retry_pose_neighbors", False)
        if recovery and getattr(self, "failed_candidate", None) and "center_low_yaw" in anchors:
            # Explore open-hand alternatives around a central offset, then
            # apply the same independent force, joint and collision gates.
            bias, angles, thumb = anchors["center_low_yaw"]
            transverse = np.array([-surface.direction[1], surface.direction[0]])
            for label, dx, dy, dz, roll, pitch, yaw in (
                    ("retry_center_left", -.003, 0., .005, 0., -2., -2.),
                    ("retry_center_right", .003, 0., .005, 0., 2., 2.),
                    ("retry_center_back", 0., -.002, .006, -2., 0., 2.),
                    ("retry_center_front", 0., .002, .006, 2., 0., -2.)):
                offset = np.r_[dx * surface.direction + dy * transverse, dz]
                extensions.append((label, bias + offset, (angles + [roll, pitch, yaw]).tolist(), thumb))
        return extensions

    def evaluate_wrench_geometry(self, row, surface, pre):
        super().evaluate_wrench_geometry(row, surface, pre)
        row["legacy_score"] = row["score"]
        row["legacy_executable"] = row["executable"]
        if not row["path"]["passed"]:
            return
        collision_free, self_gap, witness = self.combined_closure(pre, row["contacts"])
        row["combined_closure"] = dict(collision_free=collision_free, min_contact_gap_m=self_gap, witness=witness)
        contacts = []
        for i, item in enumerate(row["contacts"]):
            if not item["reachable_on_proxy"]:
                continue
            distance = item["nearest_visible_distance_m"]
            normal_factor = np.clip((item["visible_normal_agreement"] + 1.) / 2., 0., 1.)
            quality = .28 + .72 * np.exp(-distance / .008) * normal_factor
            if item["visible_patch_risk"]:
                quality *= .65
            contacts.append(CandidateContact(i, tuple(item["xyz_m"]), tuple(item["inward_normal"]),
                                             float(quality), item["remaining_closing_progress"]))
        path, clearance = row["path"], row["wrench_geometry"]
        rotation = np.asarray(row["wrist_rotation_world"])
        hover = np.asarray(row["hover"]["hover_wrist_m"])
        movement = np.asarray(row["wrist_center_world_m"]) - hover
        length = np.linalg.norm(movement)
        direction = movement / length if length > 1e-9 else np.array([0., 0., -1.])
        candidate = GraspCandidate(
            row["id"], tuple(row["wrist_center_world_m"]), tuple(map(tuple, rotation)), tuple(direction),
            tuple(row["preshape_hand_qpos_rad"]), tuple(contacts),
            clearance["min_certified_palm_gap_m"], path["min_hand_table_gap_m"], path["min_arm_joint_margin_rad"],
            collision_free, all(c["digit_limit_clip_rad"] <= .15 for c in row["contacts"]),
            float(self.measurement["uncertainty_m"]))
        config = self.episode.multifinger_options["gwgp"]
        pad_cap = min(self.cfg["soft_force_n"], self.multifinger.config["common_pad_cap_n"])
        quality = score_candidate(candidate, surface.center, self.initial_weight, pad_cap, config["friction_prior"],
                                  palm_floor_m=clearance["required_planning_palm_gap_m"],
                                  table_floor_m=clearance["required_planning_table_gap_m"])
        row["gwgp_candidate"] = candidate.to_dict()
        row["gwgp_quality"] = {**asdict(quality), "load_source": "settled table tactile force",
                               "requested_support_n": self.initial_weight, "pad_cap_n": pad_cap}
        if row["executable"] and not quality.safe:
            row.update(executable=False, failure="joint closure collision or actuator range violation")
        if row["executable"]:
            row["score"] = quality.score + .11 * row["legacy_score"]

    def combined_closure(self, pre, contacts):
        closed = np.asarray([item["synergy_contact_progress"] for item in contacts])
        # Follow both the isolated probe and the joint closing interpolation.
        # The comparison excludes all fruit pairs and runs only in scratch.
        probed = pre.copy()
        probed[PROBE] = min(.14, max(pre[PROBE], closed[PROBE] + .018))
        gap, witness = 0., None
        stages = ((pre, probed, False), (probed, closed, True))
        for start, end, spread in stages:
            for u in np.linspace(0., 1., 11):
                hand = self.hand_pose(start + u * (end - start))
                if spread:
                    hand = hand + u * self.spread
                _set_scratch(self, self.grasp_arm, hand)
                mujoco.mj_collision(self.planning_model, self.scratch)
                for point in self.scratch.contact:
                    a, b = map(int, point.geom)
                    if self.hand[a] and self.hand[b] and point.dist < gap:
                        gap = float(point.dist)
                        witness = [self.model.geom(i).name for i in (a, b)]
        return gap >= -.00004, gap, witness


class PredictionTelemetry:
    def plan_from_observation(self):
        self.prediction_rows = []
        report = super().plan_from_observation()
        self.prediction = next(item for item in report["candidates"] if item["id"] == report["selected"])
        write_json(self.folder / "gwgp_selected.json", dict(
            selected=report["selected"], policy=self.episode.gwgp_strategy,
            candidate=self.prediction.get("gwgp_candidate"), candidates=len(report["candidates"]),
            executable=sum(c["executable"] for c in report["candidates"])))
        return report

    def sample(self, phase):
        previous = getattr(self, "last_contact_sample", None)
        super().sample(phase)
        if not hasattr(self, "prediction") or self.last_contact_sample == previous:
            return
        if phase not in {"PROBE", "WRAP", "GRASP_STABLE", "LIFT", "HOLD", "TRANSPORT"}:
            return
        frame = self.multifinger.contact
        if not frame.valid:
            return
        time = float(self.data.time)
        table = self.trace[-1]["ball_table_normal_n"]
        center = self.wrench_center()
        weight = self.initial_weight
        force, margin, opposition, rotation = measured_wrench(frame.fingers, center,
                                                               self.multifinger.config["friction_prior"])
        error = force - support_goal(weight, table, "SUPPORT_CHECK" if phase != "TRANSPORT" else phase)
        wrist = self.data.site_xpos[self.wrist]
        world_rotation = self.data.site_xmat[self.wrist].reshape(3, 3)
        nominal_rotation = np.asarray(self.prediction["wrist_rotation_world"])
        nominal_wrist = np.asarray(self.prediction["wrist_center_world_m"])
        transform = world_rotation @ nominal_rotation.T
        row = dict(time_s=time, phase=phase, effective_pads=sum(f.normal_force >= .10 for f in frame.fingers),
                   table_support_n=table, measured_upward_n=float(force[2]), opposition=opposition,
                   rotation_index=rotation, friction_margin_n=margin,
                   force_residual_n=float(np.linalg.norm(error[:3])),
                   torque_residual_nm=float(np.linalg.norm(error[3:])),
                   peak_normal_n=max(f.normal_force for f in frame.fingers),
                   peak_sliding_m_s=max(f.tangential_speed for f in frame.fingers))
        for digit, observation, prediction in zip(DIGITS, frame.fingers, self.prediction["contacts"], strict=True):
            estimate = wrist + transform @ (np.asarray(prediction["xyz_m"]) - nominal_wrist)
            normal = transform @ prediction["inward_normal"]
            discrepancy = float(np.linalg.norm(estimate-observation.position_world)) if observation.in_contact else None
            agreement = float(normal @ observation.normal_world) if observation.in_contact else None
            fields = {"predicted_m": estimate, "actual_m": observation.position_world if observation.in_contact else (None,)*3}
            row.update({f"{digit}_{name}_{axis}": v for name, vec in fields.items() for axis, v in zip("xyz", vec)})
            row[f"{digit}_prediction_error_m"] = discrepancy
            row[f"{digit}_normal_cosine"] = agreement
            row[f"{digit}_normal_n"] = observation.normal_force
        self.prediction_rows.append(row)
        self.check_predicted_contact(phase, row)

    def check_predicted_contact(self, phase, row):
        pass

    def save(self, error):
        if getattr(self, "prediction_rows", None):
            write_rows(self.folder / "gwgp_tactile_validation.csv", self.prediction_rows)
        return super().save(error)


class ValidatedRecovery(PhysicalRegrasp):
    def check_predicted_contact(self, phase, row):
        if phase not in {"WRAP", "GRASP_STABLE"}:
            return
        options = self.episode.multifinger_options["gwgp"]
        start = getattr(self, "_validation_started", row["time_s"])
        self._validation_started = start
        if phase == "WRAP" and row["time_s"] - self.wrap_start < options["wrap_verify_after_s"]:
            self._validation_started = row["time_s"]
            return
        conflicts = sum((row[f"{digit}_normal_n"] >= .10)
                        and (row[f"{digit}_prediction_error_m"] > options["mismatch_distance_m"]
                             or row[f"{digit}_normal_cosine"] < options["mismatch_normal_cosine"])
                        for digit in DIGITS)
        weak_support = row["effective_pads"] < 3 or row["opposition"] < .35
        unsteady = row["peak_sliding_m_s"] > .018 and row["peak_normal_n"] >= .85 * self.cfg["soft_force_n"]
        load_trapped = (phase == "WRAP" and 1 <= row["effective_pads"] <= 2
                        and row["opposition"] < .35
                        and row["table_support_n"] >= 1.08 * self.initial_weight)
        capacity_gate = options.get("load_trapped_max_predicted_ratio")
        if capacity_gate is not None:
            capacity = self.prediction.get("gwgp_quality", {}).get("support_capacity_n")
            load_trapped = (load_trapped and capacity is not None
                            and capacity < capacity_gate * self.initial_weight)
        if not ((conflicts >= 2 and weak_support) or unsteady or load_trapped):
            self._validation_started = row["time_s"]
        elif row["time_s"] - start >= options["mismatch_dwell_s"]:
            if not hasattr(self, "recovery_events"):
                self.recovery_events = []
            self.record_recovery("tactile_mismatch", conflicts=conflicts, opposition=row["opposition"],
                                 load_trapped=load_trapped, table_support_n=row["table_support_n"])
            raise RegraspStop("Persistent predicted-contact mismatch with weak or overloaded support")

    def preshape(self):
        if self.failed_candidate is not None:
            # Require the original instantaneous check immediately before preshape.
            # A longer table-support envelope tolerates the multipart contact ripple.
            verify = self.episode.multifinger_options["gwgp"].get("retry_support_envelope", False)
            self.await_event(.55, self.dt if verify else .024, lambda: self.open_hand,
                             lambda: self.retry_supported(verify), "original support tolerance after RGB-D reacquisition")
        return super().preshape()

    def retry_supported(self, verify_envelope):
        load = self.trace[-1]["ball_table_normal_n"]
        within_tolerance = abs(load - self.support_weight()) <= .07
        envelope = (not verify_envelope or (table_support_confirmed(self.trace, self.initial_weight, self.dt)
                                            and np.max(self.normal) <= .02))
        return within_tolerance and envelope

    def recover_table_support(self, phase, captured):
        offset = self.commanded_offset()
        weight = self.initial_weight
        table = self.trace[-1]["ball_table_normal_n"]
        if (phase == "LIFT" and weight > .3 and RELEASE_MIN_RATIO <= table / weight < MIN_SETTLED_RATIO
                and np.linalg.norm(offset[:2]) <= .004 and 0. <= offset[2] <= MAX_RESEAT_M
                and not table_support_confirmed(self.trace, weight, self.dt)):
            self.stage("RECOVERY_SUPPORT", "Verify settled support in the partial transfer band")
            remaining = min(offset[2], .002)
            for _ in range(round(.60 / self.dt)):
                if table_support_confirmed(self.trace, weight, self.dt):
                    return
                reading = self.trace[-1]
                if reading["ball_table_normal_n"] < RELEASE_MIN_RATIO * weight:
                    break  # The inherited recovery owns the stricter below-band checks.
                if (self.recovery_palm_gap() < self.cfg["min_runtime_palm_clearance_m"]
                        or np.max(self.normal) > self.cfg["soft_force_n"]
                        or reading["ball_table_normal_n"] >= 1.2 * weight):
                    raise RegraspStop("Partial-support recovery exceeded the guarded reseating margin")
                if (reading["ball_table_normal_n"] < MIN_SETTLED_RATIO * weight and remaining > 0.
                        and self.adaptive_opposed_count >= 1
                        and reading["hand_vertical_support_n"] >= .10 * weight):
                    step = min(remaining, self.dt * .002)
                    offset[2] -= step
                    remaining -= step
                    self.tick(captured, offset, hold_hand=True)
                else:
                    self.tick(captured, hold_hand=True)
        return super().recover_table_support(phase, captured)
