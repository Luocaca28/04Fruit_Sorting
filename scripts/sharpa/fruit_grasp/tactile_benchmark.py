"""Paired apples, oranges and tomatoes on the existing Panda–Sharpa workbench."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from fruit_sorting.control.adaptive_force import ForceController, ForceSettings
from fruit_sorting.evaluation.tactile_benchmark import TrialEvaluation
from fruit_sorting.perception.fruit_observation import FixedFruitProvider, FrameTransform, FruitObservation
from fruit_sorting.planning.grasp_target import GraspTarget, position_target
from fruit_sorting.simulation.fruit_provider import GroundTruthFruitProvider
from fruit_sorting.sensing.tactile import TactileMonitor, TactileSettings
from grasp_roll_v2 import DIGITS, MOVE, OUT, WristIK, ease, mujoco, write_rows
from multifruit_grasp import MultiFruitScene, catalog, load_configuration, save_json


PROJECT = OUT.parents[2]
CONFIG = PROJECT / "configs/fruits/tactile_benchmark.json"
MODES = ("baseline", "adaptive")
APPROACH_STATES = {"OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRESHAPE_AND_CLOSE"}
FORCE_STATES = {"CONTACT", "FORCE_ADJUST", "LIFT", "HOLD", "TRANSPORT", "PLACE"}


class GraspFault(RuntimeError):
    """A diagnosable failure with a recovery policy."""


class BenchmarkScene(MultiFruitScene):
    def __init__(self, plan, folder, cfg, protocol, fruit, mode, xy, provider=None):
        self.provider = provider
        self.phases = protocol["phases"]
        self.protocol, self.policy = protocol, mode
        spec = catalog()[fruit]
        self.monitor = TactileMonitor(TactileSettings(**protocol["tactile"], pad_limit_n=spec["abort_force_n"]),
                                      left=(1, 2, 3, 4), right=(0,))
        self.controller = ForceController(ForceSettings(**protocol["controller"]),
                                          protocol["target_pad_n"], soft_pad_n=spec["soft_force_n"])
        self.reading = self.evaluator = None
        self.recoveries = 0
        self.risk_since = None
        self.regulating = False
        self.abnormal_latched = False
        self.frozen_hand = None
        # The perception and planning layer may use a frozen initial observation.
        # No live fruit coordinates feed the position/force control loop.
        super().__init__(plan, folder, cfg, fruit, "vision", xy)

    def get_target(self):
        source = "external" if self.provider else "sim_ground_truth"
        provider = self.provider
        if provider is None:
            ref = WristIK(self.model, self.wrist, self.reference_plan["arm"])
            wrist_offset = ref.origin - self.reference_plan["center"] - [0., 0., self.cfg["robot_mount_top_m"]]
            orientation = np.empty(4)
            mujoco.mju_mat2Quat(orientation, ref.rotation.ravel())
            provider = GroundTruthFruitProvider(self.data, self.fruit, self.spec["id"], self.fruit_label,
                                               self.spec["axes_m"], wrist_offset, orientation)
        observation = provider.observe()
        if (observation.frame_id != "world" or observation.fruit_type != self.fruit_label
                or observation.confidence < self.protocol["minimum_confidence"]):
            raise ValueError("Target requires a world-frame observation of the requested fruit with sufficient confidence")
        center = position_target(dict(valid=True, position_world_m=observation.position,
                                      source="vision" if self.provider else source),
                                 self.protocol["workspace_world_m"])
        axes = np.asarray(observation.size) / 2.
        if np.any(axes < .020) or np.any(axes > .055):
            raise ValueError("Observation size exceeds the calibrated hand envelope")
        self.observation = observation
        save_json(self.folder / "target_input.json", dict(source=source, **asdict(observation)))
        return GraspTarget(self.fruit_label, center, tuple(axes), source)

    def prepare_target(self):
        super().prepare_target()
        if self.provider is None:
            return
        observation = self.observation
        reference = self.ik
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(observation.grasp_quaternion))
        difference = reference.rotation.T @ rotation.reshape(3, 3)
        angle = np.arccos(np.clip((np.trace(difference)-1.) / 2., -1., 1.))
        separation = np.linalg.norm(reference.origin - observation.grasp_position)
        if (separation > self.protocol["external_wrist_max_offset_m"]
                or angle > self.protocol["external_wrist_max_orientation_rad"]):
            raise ValueError("External wrist pose is outside the calibrated grasp envelope")
        reference.origin = np.asarray(observation.grasp_position)
        reference.rotation = rotation.reshape(3, 3)
        self.grasp_arm = reference.solve(np.zeros(3), self.grasp_arm)
        self.ik = WristIK(self.planning_model, self.wrist, self.grasp_arm)
        self.start = self.data.site_xpos[self.wrist] - self.ik.origin

    def initialize_feedback(self):
        super().initialize_feedback()
        self.monitor.reset()
        self.reading = None
        self.risk_since = None
        self.abnormal_latched = False

    def sample(self, phase):
        error = None
        try:
            super().sample(phase)
        except RuntimeError as exc:
            error = exc
        if getattr(self, "scene_ready", False):
            self.record_tactile(phase)
            if self.reading.invalid_sample:
                raise GraspFault("invalid_tactile") from error
            if self.reading.abnormal_force and (error is None or str(error).startswith("Configured finger force abort")):
                raise GraspFault("force_safety_limit") from error
        if error is not None:
            raise error

    def record_tactile(self, phase):
        row = self.trace[-1]
        reading = self.monitor.update(self.data.time, [row[f"touch_{digit}_n"] for digit in DIGITS])
        self.reading = reading
        target = self.controller.targets.sum() if self.regulating and phase in FORCE_STATES | {"RECOVERY"} else None
        row.update(tactile_phase="APPROACH" if phase in APPROACH_STATES else phase,
                   touch_left_raw_n=reading.raw_left_force, touch_right_raw_n=reading.raw_right_force,
                   touch_left_filtered_n=reading.left_force, touch_right_filtered_n=reading.right_force,
                   touch_total_raw_n=reading.raw_left_force + reading.raw_right_force,
                   touch_total_filtered_n=reading.total_force, target_total_n=target,
                   force_imbalance=reading.force_imbalance, contact_detected=int(reading.contact_detected),
                   single_side_contact=int(reading.single_side_contact),
                   bilateral_contact=int(reading.bilateral_contact), contact_lost=int(reading.contact_lost),
                   slip_risk=int(phase in TrialEvaluation.AIR_STATES | {"PLACE"}
                                 and (phase != "PLACE" or not self.table_has_load()) and self.support_at_risk()),
                   abnormal_force=int(reading.abnormal_force), invalid_tactile=int(reading.invalid_sample))
        for digit, load in zip(DIGITS, reading.filtered_forces):
            row[f"benchmark_filtered_{digit}_n"] = load
        if reading.contact_lost and (phase in FORCE_STATES or (phase == "RECOVERY" and self.regulating)):
            self.note("contact_lost", "Debounced loss of bilateral tactile contact")
        if reading.abnormal_force and not self.abnormal_latched:
            self.note("tactile_fault", "Invalid reading or raw tactile force exceeded limit")
        self.abnormal_latched = reading.abnormal_force
        if self.evaluator is not None:
            self.evaluator.update(phase, row["ball_clearance_mm"] / 1000., row["ball_table_normal_n"],
                                  (row["ball_m_x"], row["ball_m_y"]), row["sphere_speed_m_s"])

    def grasp_command(self, u=None):
        if self.policy == "baseline":
            return self.frozen_hand
        self.progress = self.controller.update(self.progress, self.reading.filtered_forces,
                                               self.regulating, self.reading.raw_forces, self.dt)
        spread = ease((self.data.time - self.close_started) / self.phases["spread_ramp_s"]) * self.spread
        return self.hand_pose(self.progress) + spread

    def ready_force(self):
        c, r = self.phases, self.reading
        enough_pads = np.count_nonzero(np.asarray(r.filtered_forces) >= c["loaded_pad_threshold_n"])
        return (r.bilateral_contact and r.total_force >= c["force_ready_fraction"] * self.controller.targets.sum()
                and enough_pads >= c["minimum_loaded_pads"] and not r.imbalanced)

    def close(self):
        c = self.phases
        self.stage("CONTACT", "At the pregrasp wrist target; begin finger closure")
        self.close_started = self.data.time
        if self.policy == "baseline":
            start = self.data.ctrl[7:].copy()
            goal = np.asarray(self.protocol["baseline_hand_rad"][self.fruit_label])
            self.frozen_hand = np.clip(goal, self.command_lo, self.hi[7:] - 2e-6)
            profile = np.vstack((np.r_[0., start], self.protocol["baseline_close_profile"][self.fruit_label]))
            end_time = profile[-1, 0] + c["force_ready_dwell_s"]
            for _ in range(round(end_time / self.dt)):
                elapsed = self.data.time - self.close_started + self.dt
                goal = (np.array([np.interp(elapsed, profile[:, 0], joint) for joint in profile[:, 1:].T])
                        if elapsed < profile[-1, 0] else self.frozen_hand)
                self.tick(goal, np.zeros(3))
            return
        self.regulating = False
        try:
            self.await_event(c["contact_timeout_s"], self.dt, self.grasp_command,
                             lambda: self.reading.bilateral_contact, "bilateral touch")
        except RuntimeError as exc:
            if type(exc) is RuntimeError and "timed out" in str(exc):
                raise GraspFault("bilateral_contact_timeout") from exc
            raise
        self.regulating = True
        self.stage("FORCE_ADJUST", "Bilateral contact confirmed; regulate individual pad loads")
        try:
            self.await_event(c["force_timeout_s"], c["force_ready_dwell_s"],
                             self.grasp_command, self.ready_force, "stable tactile load")
        except RuntimeError as exc:
            if type(exc) is RuntimeError and "timed out" in str(exc):
                raise GraspFault("insufficient_force_timeout") from exc
            raise

    def check_wrist(self, offset):
        error = np.linalg.norm(self.data.site_xpos[self.wrist] - self.ik.origin - offset)
        if error > self.phases["wrist_tolerance_m"]:
            raise GraspFault(f"wrist_tracking_error_{error:.4f}_m")

    def recover_contact(self):
        previous = self.state
        if self.recoveries >= self.phases["max_retries"]:
            raise GraspFault("carry_recovery_budget_exhausted")
        self.recoveries += 1
        self.stage("RECOVERY", "Sustained asymmetric or lost tactile support; pause the wrist and reacquire")
        try:
            self.await_event(self.phases["recovery_timeout_s"], self.phases["force_ready_dwell_s"],
                             self.grasp_command, self.ready_force, "tactile support during carry recovery")
        except RuntimeError:
            self.note("recovery_failed", "Support did not return safely")
            raise
        self.note("recovery_succeeded", "Tactile support returned while the wrist was paused")
        self.stage(previous, "Resume the shared arm trajectory")
        self.risk_since = None

    def support_at_risk(self):
        r, c = self.reading, self.phases
        loaded_pads = np.count_nonzero(np.asarray(r.filtered_forces) >= c["loaded_pad_threshold_n"])
        return (not r.bilateral_contact or r.imbalanced or loaded_pads < c["carry_minimum_pads"]
                or r.total_force < c["carry_minimum_normal_n"])

    def carry_guard(self):
        if self.policy == "baseline":
            return
        if not self.support_at_risk():
            self.risk_since = None
        elif self.risk_since is None:
            self.risk_since = self.data.time
            self.note("slip_risk", "Tactile asymmetry or loss of bilateral support")
        elif self.data.time - self.risk_since >= self.phases["risk_dwell_s"]:
            self.recover_contact()

    def table_has_load(self):
        return self.trace[-1]["ball_table_normal_n"] >= self.phases["support_fraction"] * self.support_weight()

    def place(self, lift, move, seat):
        c = self.phases
        duration = c["place_s"] * self.cfg["place_duration_scale"]
        start = lift + move
        support_time = 0.
        for step in range(1, round(duration / self.dt) + 1):
            phase = ease(step * self.dt / duration)
            offset = start + phase * (seat - start)
            self.tick(self.grasp_command(), offset)
            if self.table_has_load():
                support_time += self.dt
                if support_time >= c["support_dwell_s"]:
                    return offset
            else:
                support_time = 0.
                self.carry_guard()
        self.await_event(c["release_timeout_s"], c["support_dwell_s"], self.grasp_command,
                         self.table_has_load, "workbench support")
        return seat

    def unload(self, timeout):
        self.regulating = False
        dwell = 0.
        for _ in range(round(timeout / self.dt)):
            try:
                self.tick(self.release_hand)
            except GraspFault as exc:
                # The commanded motion is opening, so continue unloading an overlimit
                # contact. Never continue stepping an invalid observation.
                if str(exc) != "force_safety_limit":
                    raise
            if not self.reading.contact_detected and max(self.reading.raw_forces) < .02:
                dwell += self.dt
                if dwell >= self.phases["support_dwell_s"]:
                    return
            else:
                dwell = 0.
        raise GraspFault("release_contact_timeout")

    def safe_exit(self, during_carry):
        self.regulating = False
        if during_carry:
            # Stop the arm, keep the last bounded setpoint, and do not advance
            # an unsupported transport path. On a force trip actively unload.
            if self.reading.abnormal_force and not self.reading.invalid_sample:
                self.unload(self.phases["release_timeout_s"])
                return "wrist held; force trip unloaded"
            return "physics stopped at last bounded targets"
        if self.reading.invalid_sample:
            return "physics stopped after invalid sensing"
        self.unload(self.phases["release_timeout_s"])
        return "wrist held and pads unloaded"

    def confirm_support(self):
        """Optional probe before entering the normal lift."""
        return np.zeros(3)

    def execute(self):
        c = self.phases
        self.stage("APPROACH", "Begin the shared Panda trajectory")
        self.approach()
        self.preshape()
        self.check_wrist(np.zeros(3))
        reset_pose = self.progress.copy()
        self.grasp_start = self.data.time
        scratch = self.scratch
        scratch.qpos[:29] = self.data.qpos[:29]
        mujoco.mj_kinematics(self.planning_model, scratch)
        gaps = [mujoco.mj_geomDistance(self.planning_model, scratch, pad, self.ball, .12, None)
                for pad in self.pad_ids]
        changes = []
        for index, pad in enumerate(self.pad_ids):
            scratch.qpos[7:29] = self.data.qpos[7:29] + self.protocol["closing_direction_probe_rad"] * self.plan["dirs"][index]
            mujoco.mj_kinematics(self.planning_model, scratch)
            changes.append(mujoco.mj_geomDistance(self.planning_model, scratch, pad, self.ball, .12, None) - gaps[index])
        self.scene_info["positive_closure_gap_change_m"] = dict(zip(DIGITS, changes))
        self.scene_info["closing_direction_probe_rad"] = self.protocol["closing_direction_probe_rad"]
        save_json(self.folder / "scene_geometry.json", self.scene_info)
        while True:
            try:
                self.close()
                lift_origin = self.confirm_support()
                if self.recoveries:
                    self.note("recovery_succeeded", "Retry established stable tactile load")
                break
            except GraspFault as exc:
                if (self.policy != "adaptive" or self.recoveries >= c["max_retries"]
                        or str(exc) not in {"bilateral_contact_timeout", "insufficient_force_timeout", "force_safety_limit",
                                         "support_not_verified"}):
                    raise
                self.recoveries += 1
                self.stage("RECOVERY", f"{exc}; unload and return to the calibrated preshape")
                self.unload(c["release_timeout_s"])
                pre = self.data.ctrl[7:].copy()
                self.path(np.zeros(3), np.zeros(3), c["recovery_timeout_s"],
                          lambda u: pre + u * (self.hand_pose(reset_pose) - pre))
                self.progress = reset_pose.copy()
                self.note("recovery_rearmed", "Open-pose unload and preshape completed; retry is armed")
        self.lift_relative = self.relative()
        self.lift_started = self.data.time
        self.stage("LIFT", "Begin shared lift trajectory")
        lift, move, seat_offset = self.travel_offsets()
        self.path(lift_origin, lift, c["lift_s"], self.grasp_command, self.carry_guard)
        self.check_wrist(lift)
        self.stage("HOLD", "Wrist reached free-lift waypoint")
        self.path(lift, lift, c["hold_s"], self.grasp_command, self.carry_guard)
        self.stage("TRANSPORT", "Hold interval elapsed; execute shared transport path")
        self.path(lift, lift + move, c["transport_s"], self.grasp_command, self.carry_guard)
        self.check_wrist(lift + move)
        self.stage("PLACE", "Wrist reached transport waypoint; lower toward table")
        seat = self.place(lift, move, move + seat_offset)
        self.stage("RELEASE", "Workbench support confirmed")
        self.regulating = False
        held = self.data.ctrl[7:].copy()
        self.path(seat, seat, c["release_s"], lambda u: held + u * (self.release_hand - held))
        self.await_event(c["release_timeout_s"], c["support_dwell_s"], lambda: self.release_hand,
                         lambda: self.table_has_load() and not self.reading.contact_detected, "unloaded pads on supported fruit")
        self.stage("RETREAT", "Pads unloaded with workbench support")
        self.retreat(seat, move)
        self.await_event(self.cfg["settle_timeout_s"], c["support_dwell_s"], lambda: self.open_hand,
                         lambda: self.table_has_load() and not self.reading.contact_detected,
                         "stable support after retreat")


def trial_metrics(scene, seed, fruit, mode, xy, failure, phase):
    base = dict(seed=seed, fruit=fruit, mode=mode, initial_x_m=float(xy[0]), initial_y_m=float(xy[1]),
                valid=scene is not None, failure_phase=phase if failure else "", failure_reason=failure)
    if scene is None:
        return dict(base, grasp_success=False, transport_success=False, success=False, dropped=False,
                    peak_pad_n=None, peak_total_n=None, carry_mean_n=None, carry_std_n=None,
                    above_limit_s=None, max_relative_displacement_mm=None, contact_loss_count=None,
                    recoveries=None, grasp_time_s=None, duration_s=None)
    rows = scene.trace
    limits = scene.monitor.settings
    loads = np.array([[row[f"touch_{d}_n"] for d in DIGITS] for row in rows], dtype=float)
    loads[~np.isfinite(loads)] = np.nan
    total = loads.sum(axis=1)
    carry = [row["touch_total_raw_n"] for row in rows if row["phase"] in TrialEvaluation.AIR_STATES
             and not row["invalid_tactile"]]
    peak = np.nanmax(loads, axis=1)
    relative = [row["relative_slip_mm"] for row in rows if row["phase"] in TrialEvaluation.AIR_STATES
                and "relative_slip_mm" in row]
    evaluated = scene.evaluator
    return dict(base, grasp_success=bool(evaluated.grasp_success), transport_success=bool(evaluated.transport_success),
                success=evaluated.success, dropped=bool(evaluated.dropped), peak_pad_n=float(np.nanmax(peak)),
                peak_total_n=float(np.nanmax(total)), carry_mean_n=float(np.mean(carry)) if carry else None,
                carry_std_n=float(np.std(carry)) if carry else None,
                above_limit_s=float(scene.dt * np.count_nonzero((peak > limits.pad_limit_n)
                                                                | (total > limits.total_limit_n))),
                max_relative_displacement_mm=max(relative, default=None),
                contact_loss_count=sum(event["event"] == "contact_lost" for event in scene.events),
                recoveries=scene.recoveries,
                grasp_time_s=float(getattr(scene, "lift_started", scene.data.time) - scene.grasp_start)
                if hasattr(scene, "grasp_start") else None, duration_s=float(scene.data.time))


def run_case(folder, protocol, fruit, mode, seed, provider=None, *, scene_type=BenchmarkScene, on_scene=None):
    folder.mkdir(parents=True, exist_ok=False)
    cfg, plan = load_configuration()
    xy = plan["center"][:2] + np.random.default_rng(seed).uniform(-1., 1., 2) * protocol["xy_jitter_m"]
    failure, failure_phase, scene = "", "", None
    with (folder / "simulation.log").open("x", encoding="utf-8") as log, redirect_stdout(log):
        try:
            scene = scene_type(plan, folder, cfg, protocol, fruit, mode, xy, provider)
            scene.evaluator = TrialEvaluation(protocol["evaluation"], scene.dt, scene.start_ball[:2], MOVE[:2])
            save_json(folder / "scene_geometry.json", scene.scene_info)
            scene.execute()
        except (OSError, ValueError, RuntimeError) as exc:
            failure = str(exc)
            failure_phase = scene.state if scene else "SCENE_SETUP"
            if scene:
                scene.note("failure", failure)
                try:
                    during_carry = hasattr(scene, "lift_started")
                    if mode == "adaptive" and scene.state != "RECOVERY":
                        scene.stage("RECOVERY", "Terminate failed trajectory safely")
                    action = scene.safe_exit(during_carry)
                    scene.note("safe_exit", action)
                except RuntimeError as stop:
                    scene.note("safe_exit", f"Physics stopped at last bounded targets: {stop}")
            else:
                print(f"Scene setup failed: {failure}", flush=True)
        if scene:
            row = scene.trace[-1]
            scene.evaluator.finish(not failure, row["ball_clearance_mm"] / 1000., row["sphere_speed_m_s"],
                                   (row["ball_m_x"], row["ball_m_y"]),
                                   row["ball_table_normal_n"] >= scene.phases["support_fraction"] * scene.support_weight(),
                                   scene.reading.contact_detected)
            if not failure and not scene.evaluator.success:
                failure_phase, failure = "EVALUATION", "Physical grasp, transport or final placement criteria failed"
            scene.stage("SUCCESS" if scene.evaluator.success else "FAILED", failure or "Physical acceptance satisfied")
    if scene:
        for name, rows in (("grasp_trajectory", scene.trace), ("grasp_events", scene.events),
                           ("grasp_contact_force", scene.forces), ("grasp_contact_pairs", scene.contacts)):
            write_rows(folder / f"{name}.csv", rows)
        if on_scene is not None:
            on_scene(scene)
    result = trial_metrics(scene, seed, fruit, mode, xy, failure, failure_phase)
    save_json(folder / "metrics.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--mode", choices=("paired", *MODES), default="paired")
    parser.add_argument("--fruit", choices=tuple(catalog()))
    parser.add_argument("--trials", type=int, help="Number of seeds per policy")
    parser.add_argument("--seed", type=int, help="First seed")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent independent trials")
    parser.add_argument("--target-json", type=Path, help="External FruitObservation message")
    parser.add_argument("--frame-transform", type=Path, help="Optional FrameTransform JSON to world")
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())
    count = args.trials if args.trials is not None else protocol["pairs"]
    first = args.seed if args.seed is not None else protocol["first_seed"]
    if count < 1 or first < 0 or args.jobs < 1:
        parser.error("Trials and jobs must be positive and seed must be nonnegative")
    fruit = args.fruit or protocol["default_fruit"]
    modes = MODES if args.mode == "paired" else (args.mode,)
    provider = None
    if args.frame_transform and not args.target_json:
        parser.error("--frame-transform requires --target-json")
    if args.target_json:
        if args.mode == "paired" or count != 1:
            parser.error("--target-json requires a single policy and --trials 1")
        try:
            observation = FruitObservation(**json.loads(args.target_json.read_text()))
            if args.frame_transform:
                transform = FrameTransform(**json.loads(args.frame_transform.read_text()))
                observation = transform.to_world(observation)
            provider = FixedFruitProvider(observation)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=False)
    controller_config, plan = load_configuration()
    save_json(args.output / "experiment_config.json", dict(protocol=protocol, fruit=fruit, modes=modes,
              seeds=list(range(first, first + count)), fruit_parameters=catalog()[fruit], command=sys.argv,
              controller_config=controller_config, plan={k: v.tolist() for k, v in plan.items()},
              mujoco=mujoco.__version__, python=sys.version, numpy=np.__version__,
              code_sha256={str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (Path(__file__).resolve(), PROJECT / "src/fruit_sorting/sensing/tactile.py",
                                     PROJECT / "src/fruit_sorting/control/adaptive_force.py",
                                     PROJECT / "src/fruit_sorting/evaluation/tactile_benchmark.py")}))
    cases = [(args.output / mode / f"seed_{seed}", protocol, fruit, mode, seed, provider)
             for seed in range(first, first + count) for mode in modes]
    if args.jobs == 1:
        results = [run_case(*case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_case, *case) for case in cases]
            results = [future.result() for future in futures]
    write_rows(args.output / "summary.csv", results)
    return int(any(not row["valid"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
