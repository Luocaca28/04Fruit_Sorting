"""Supported, single-retry recovery for the scanned-mango workbench."""

import argparse
from functools import partial
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from adaptive_grasp import ROOT, execute, load, make_config
from adaptive_planner import _set_scratch
from continuous_sorting import LiveGrasp
from fruit_sorting.perception.mango_multitarget import detect_mangoes
from fruit_sorting.perception.mango_rgbd import above_table_cloud
from fruit_sorting.perception.rgbd import Camera
from grasp_roll_v2 import ease
from multifinger_mango import MangoMultifingerBench
from single_scan_scene import write_json


RECOVERY_SAMPLE_S = .080
RELEASE_MIN_RATIO = .80
MIN_SETTLED_RATIO = .92
MAX_SUPPORT_RATIO = 1.20
EARLY_SELF_CONTACT_RATIO = .65
MAX_RESEAT_M = .008
RECOVERABLE_PHASES = {"PRESHAPE_AND_CLOSE", "PROBE", "CONTACT_CONFIRMED", "WRAP",
                      "GRASP_STABLE", "LIFT"}
REFERENCE = ROOT / "configs/experiments/wrench_v2.json"


class RegraspStop(RuntimeError):
    """A retry cannot continue safely from the current physical state."""


def table_support_confirmed(rows, weight, dt):
    window = round(RECOVERY_SAMPLE_S / dt)
    if weight <= .3 or len(rows) < window:
        return False
    last = rows[-window:]
    load = np.asarray([row["ball_table_normal_n"] / weight for row in last])
    return bool(np.min(load) >= RELEASE_MIN_RATIO and np.median(load) >= MIN_SETTLED_RATIO
                and np.max(load) <= MAX_SUPPORT_RATIO)


def require_release_support(row, weight):
    load = row["ball_table_normal_n"]
    if not (weight > .3 and RELEASE_MIN_RATIO * weight <= load <= MAX_SUPPORT_RATIO * weight):
        raise RegraspStop("Measured table support fell outside the guarded interval during release")


class PhysicalRegrasp:
    """Use the same live physics, sensors and safety guards on a second approach."""

    failed_candidate = None
    retry = None
    retry_error = ""
    retreat_completed = False

    def evaluate_wrench_geometry(self, row, surface, pre):
        super().evaluate_wrench_geometry(row, surface, pre)
        if row["id"] == self.failed_candidate and row["executable"]:
            row.update(executable=False, failure="excluded after first physical attempt")

    def sample(self, phase):
        super().sample(phase)
        if phase in {"RECOVERY_RELEASE", "RECOVERY_RETREAT", "RETURN_HOME"} and self.recovery_active:
            require_release_support(self.trace[-1], self.initial_weight)
            if self.recovery_palm_gap() < self.cfg["min_runtime_palm_clearance_m"]:
                raise RegraspStop("Palm clearance fell below the runtime floor during recovery")
        if phase in {"PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE"}:
            self_n = self.trace[-1]["hand_self_normal_n"]
            if self_n >= EARLY_SELF_CONTACT_RATIO * self.cfg["self_contact_abort_n"]:
                raise RegraspStop(f"Rising self-contact reached the early retreat threshold {self_n:.3f} N")

    @property
    def recovery_active(self):
        return getattr(self, "_rec_active", False)

    def recovery_palm_gap(self):
        # Use the existing workbench clearance reading. The RGB-D certificate
        # handles numerical zero in disjoint mesh queries, as in V2 approach.
        gap = min(self.pose_gaps(self.data, self.palm_colliders))
        if gap >= self.cfg["min_runtime_palm_clearance_m"]:
            return gap
        _set_scratch(self, self.data.qpos[:7], self.data.qpos[7:29])
        return self.certified_palm_gap()

    def run_once(self):
        return super().run()

    def run(self):
        self.first_error = ""
        self.recovery_events = []
        try:
            self.run_once()
        except RuntimeError as first:
            self.first_error = str(first)
            failed_phase = self.state
            self.record_recovery("first_failure", phase=failed_phase, reason=self.first_error)
            if not self.can_attempt_retreat(failed_phase):
                self.record_recovery("safe_stop", reason="Recovery entry guards unavailable or exceeded")
                raise
            candidates = load(self.folder / "adaptive_candidates.json")
            try:
                self.retreat_supported(failed_phase)
                fresh = self.episode.reobserve(self.measurement)
                self.record_recovery("reobserved", track_id=fresh["track_id"])
                folder = self.folder.parent / "track_01_retry_01"
                folder.mkdir()
                self.episode.transition("TARGET_SELECT", fresh["decision"]["reason"])
                self.retry = self.episode.create_grasp(self.fruit, fresh, folder)
                self.retry.failed_candidate = candidates["selected"]
                self.retry.run_once()
                self.record_recovery("retry_grasp_completed")
            except RuntimeError as exc:
                self.retry_error = str(exc)
                self.record_recovery("safe_stop", reason=self.retry_error)
                raise RuntimeError(self.retry_error) from first

    def record_recovery(self, event, **extra):
        self.recovery_events.append(dict(time_s=float(self.data.time), event=event, **extra))

    def can_attempt_retreat(self, phase):
        if phase not in RECOVERABLE_PHASES or not self.trace or self.episode.collisions:
            return False
        row = self.trace[-1]
        return (np.isfinite(self.data.sensordata).all()
                and not np.any(self.data.warning.number)
                and np.max(self.normal) <= self.cfg["soft_force_n"]
                and row["hand_self_normal_n"] < self.cfg["self_contact_abort_n"]
                and row["hand_table_normal_n"] <= self.cfg["hand_table_abort_n"]
                and row["ball_nonpad_normal_n"] <= self.cfg["nonpad_abort_n"]
                and row["max_penetration_mm"] <= 1.5
                and self.recovery_palm_gap() >= self.cfg["min_runtime_palm_clearance_m"])

    def commanded_offset(self):
        # Continue from the existing wrist position target. Using the measured
        # deflected pose as an IK target can drive the loaded hand downward.
        scratch = self.ik.data
        scratch.qpos[:7] = self.data.ctrl[:7]
        mujoco.mj_kinematics(self.ik.model, scratch)
        return scratch.site_xpos[self.wrist].copy() - self.ik.origin

    def recover_table_support(self, phase, captured):
        if table_support_confirmed(self.trace, self.initial_weight, self.dt):
            return
        offset = self.commanded_offset()
        supported = self.trace[-1]["ball_table_normal_n"] >= RELEASE_MIN_RATIO * self.initial_weight
        if not supported and (phase != "LIFT" or np.linalg.norm(offset[:2]) > .004
                              or abs(offset[2]) > MAX_RESEAT_M):
            raise RegraspStop("No supported recovery or certified near-table lowering at current pose")
        self.stage("RECOVERY_SUPPORT", "Verify tactile table support before releasing")
        travel = 0.
        for _ in range(round(2.9 / self.dt)):
            if self.recovery_palm_gap() < self.cfg["min_runtime_palm_clearance_m"]:
                raise RegraspStop("Palm clearance fell below the runtime floor during support verification")
            row = self.trace[-1]
            if table_support_confirmed(self.trace, self.initial_weight, self.dt):
                return
            supported = row["ball_table_normal_n"] >= RELEASE_MIN_RATIO * self.initial_weight
            if (row["ball_table_normal_n"] > MAX_SUPPORT_RATIO * self.initial_weight
                    or np.max(self.normal) > self.cfg["soft_force_n"]):
                raise RegraspStop("Contact force exceeded the guarded reseating margin")
            target_offset = None
            if not supported:
                if (phase != "LIFT" or travel >= MAX_RESEAT_M or offset[2] <= -MAX_RESEAT_M
                        or row["tip_count"] < 3
                        or row["opposing_pad_cosine"] >= -.40
                        or row["hand_vertical_support_n"] < .15 * self.initial_weight):
                    raise RegraspStop("Opposing support or guarded lowering travel exhausted")
                delta = .0015 * self.dt
                offset[2] -= delta
                travel += delta
                target_offset = offset
            self.tick(captured, target_offset, hold_hand=True)
        raise RegraspStop("Table support dwell timed out")

    def retreat_supported(self, failed_phase):
        captured = self.data.ctrl[7:].copy()
        self.recover_table_support(failed_phase, captured)
        self.record_recovery("support_confirmed", table_n=self.trace[-1]["ball_table_normal_n"],
                             settled_weight_n=self.initial_weight)
        self._rec_active = True
        offset = self.commanded_offset()
        try:
            self.stage("RECOVERY_RELEASE", "Hold arm position and unload the supported fruit")
            # Rewind the hand to its pre-probe posture, then reverse the
            # approach along the previously planned vertical corridor.
            preshape = self.scene_info.get("preshape_progress")
            desired = self.hand_pose(np.asarray(preshape)) if preshape is not None else self.open_hand
            release_steps = round(1.10 / self.dt)
            for step in range(1, release_steps + 1):
                self.tick(captured + ease(step / release_steps) * (desired - captured))
            if np.any(self.normal > .02) or self.trace[-1]["hand_self_normal_n"] > .10:
                raise RegraspStop("Residual pad load or hand self-contact after supported opening")
            self.record_recovery("released")

            self.stage("RECOVERY_RETREAT", "Reverse through the planned clearance corridor")
            initial_z = float(self.data.site_xpos[self.wrist, 2])
            raised = np.array([*offset[:2], max(self.hover[2], offset[2] + .055)])
            self.path(offset, raised, 1.50, lambda u: desired + u * (self.open_hand - desired))
            self.await_event(.42, .10, lambda: self.open_hand,
                             lambda: table_support_confirmed(self.trace, self.initial_weight, self.dt),
                             "supported rest after physical withdrawal")
            if np.any(self.normal > .02):
                raise RegraspStop("Pad contact persisted after withdrawing")
            actual_raise_mm = 1000. * (self.data.site_xpos[self.wrist, 2] - initial_z)
            if actual_raise_mm < 45.:
                raise RegraspStop("Physical wrist withdrawal missed the clearance waypoint")
            self.retreat_completed = True
            self.record_recovery("retreated", wrist_raise_mm=actual_raise_mm)
            # Base LiveGrasp home motion stays on the bounded actuator path.
            # Standby is needed for unoccluded fixed-camera reobservation.
            LiveGrasp.return_home(self)
        finally:
            self._rec_active = False

    def return_home(self):
        if self.retry is not None:
            return self.retry.return_home()
        return super().return_home()

    def save(self, error):
        first_error = getattr(self, "first_error", "")
        first = super().save(first_error or error)
        if self.retry is not None:
            result = self.retry.save(self.retry_error or error)
        else:
            result = first
        if first_error:
            write_json(self.folder / "first_attempt_metrics.json", first)
        first_motion = any(row["phase"] == "OPEN_APPROACH" for row in self.trace[1:])
        second_motion = (self.retry is not None
                         and any(row["phase"] == "OPEN_APPROACH" for row in self.retry.trace[1:]))
        recovery = dict(first_physical_approach=first_motion,
                        first_attempt_success=not first_error and not error,
                        final_attempt_success=not error,
                        physical_regrasp_count=int(second_motion),
                        retreat_completed=self.retreat_completed,
                        retry_directory=str(self.retry.folder.name) if self.retry is not None else None,
                        retry_error=self.retry_error or None,
                        events=getattr(self, "recovery_events", []))
        write_json(self.folder / "physical_regrasp.json", recovery)
        return {**result, "physical_regrasp": recovery, "error": error}


class PhysicalRegraspBench(MangoMultifingerBench):
    def grasp_type(self, body):
        base = super().grasp_type(body)

        class Grasp(PhysicalRegrasp, base):
            pass

        return Grasp

    def finish(self, error, observe_only):
        passed = super().finish(error, observe_only)
        summary_path = self.output / "summary.json"
        summary = load(summary_path)
        recovery = [trial["physical_regrasp"] for trial in self.results if "physical_regrasp" in trial]
        summary["retries"] = sum(record["physical_regrasp_count"] for record in recovery)
        summary["supported_retreats"] = sum(record["retreat_completed"] for record in recovery)
        write_json(summary_path, summary)
        return passed

    def reobserve(self, previous):
        self.scan()
        packet = self.scans[-1]
        detections = packet["detections"]
        if len(detections) != 1:
            raise RegraspStop("Fresh RGB-D did not isolate one infeed fruit")
        target, = detections
        if (target["track_id"] != previous["track_id"] or not target["decision"]["motion_authorized"]
                or target["decision"]["bin"] != previous["decision"]["bin"]):
            raise RegraspStop("Fresh RGB-D failed the existing track association or route gate")
        folder = self.output / packet["folder"]
        calibration = load(folder / "calibration.json")
        extrinsic = np.asarray(calibration["optical_to_world"])
        camera = Camera(calibration["width"], calibration["height"], calibration["K"][0][0],
                        extrinsic[:3, :3], extrinsic[:3, 3])
        rgb = cv2.cvtColor(cv2.imread(str(folder / "rgb.png")), cv2.COLOR_BGR2RGB)
        depth = np.load(folder / "depth_m.npy")
        measured, masks = detect_mangoes(rgb, depth, camera, self.top, self.config["scan_rois_world_xy_m"])
        if len(measured) != 1:
            raise RegraspStop("Fresh point cloud did not contain a unique isolated component")
        cloud, _ = above_table_cloud(rgb, depth, camera, self.top)
        self.cloud = cloud[masks[0]]
        np.save(folder / "visible_points_world_m.npy", self.cloud)
        np.save(folder / "component_mask.npy", masks[0])
        self.selected = target
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--condition", required=True, choices=("mango_002", "mango_003", "mango_004_pose"))
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    suite = load(REFERENCE)
    config = {**suite["mango"], **suite["conditions"][args.condition]["mango"]}
    cfg_path = ROOT / config["config"]
    case_id = config["case"]
    cases = load(cfg_path)
    case = next(case for case in cases["cases"] if case["id"] == case_id)
    nominal = make_config(cases, case)["initial_scene"][0]["xy_m"]
    xy = np.asarray(nominal) + np.random.default_rng(args.seed).uniform(-1., 1., 2) * config["xy_jitter_m"]
    options = dict(allocation=suite["allocation"], wrench=suite["wrench"], method="ours_v2",
                   geometry=suite["geometry"], disturbance={})
    case = {**case, "seed": args.seed, "xy_m": xy.tolist(), "yaw_deg": case["yaw_deg"] + config["yaw_delta_deg"]}
    factory = partial(PhysicalRegraspBench, method="ours_v2", options=options)
    return execute(args.output, cfg_path, case_id, "D", case_overrides=case, bench_factory=factory)


if __name__ == "__main__":
    raise SystemExit(main())
