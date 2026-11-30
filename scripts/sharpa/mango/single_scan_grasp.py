"""Execute a single RGB-D guided scan grasp with the existing 2.2 s HOLD."""
import argparse
from collections import deque
import csv
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"fruit_grasp"))

from day3_hold import HOLD_SECONDS, HoldScene, evaluate_hold
from fruit_sorting.control.fruit_grasp import open_pose
from fruit_sorting.planning.grasp_target import GraspTarget
from fruit_sorting.simulation.fruit_models import vector
from fruit_sorting.simulation.mango_scene import open_scene
from grasp_humanlike import metrics
from grasp_roll_v2 import ACTIVE_N, DIGITS, LIFT, WristIK, home_data
from multifruit_grasp import MultiFruitScene, load_configuration

from single_scan_scene import (
    BASE_SCENE, CONFIG, bin_centers, evaluate_measurement, install_specimen, load_specimen,
    measure_and_save, world_vertices, write_json,
)

SPECIMENS = [f"mango_scan_{i:03d}" for i in range(1, 5)]


class ScanGrasp(HoldScene):
    def __init__(self, plan, folder, controller, experiment, mesh_dir, meta, args):
        self.experiment, self.mesh_dir, self.meta, self.args = experiment, mesh_dir, meta, args
        self.reference_plan = plan
        self.palm_gap_history = deque(maxlen=5)
        super().__init__(plan, folder, controller)

    def configure_scene(self, plan):
        super().configure_scene(plan)
        path = self.folder/"grasp.xml"
        install_specimen(path, path, self.mesh_dir, self.meta, self.experiment,
                         textured_variant=self.args.synthetic_defect, physical_bins=True,
                         yaw_deg=self.args.yaw_deg)
        pad_names = [self.model.geom(i).name for i in self.pad_ids]
        self.model = model = mujoco.MjModel.from_xml_path(str(path))
        self.ball = model.geom("fruit_collision").id
        self.visual = model.geom("mango_visual_geom").id
        mesh = model.geom_dataid[self.ball]
        start = model.mesh_vertadr[mesh]
        self.collision_vertices = np.asarray(model.mesh_vert[start:start+model.mesh_vertnum[mesh]], dtype=float)
        self.table = model.geom("grasp_table").id
        self.bin_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("bin_")}
        self.pad_ids = [model.geom(name).id for name in pad_names]
        self.pad_index = {i: k for k, i in enumerate(self.pad_ids)}
        names = [model.body(int(body)).name for body in model.geom_bodyid]
        self.hand = np.array([name.startswith("wave_") for name in names])
        self.arm = np.array([name.startswith("link") for name in names])
        self.data = home_data(model)
        self.mass = float(model.body_mass[self.fruit])
        support = []
        for step in range(round(2.0/self.dt)):
            mujoco.mj_step(model, self.data)
            if step % 10 == 0 and self.data.time >= 1.6:
                support.append(self.table_force())
        self.data.time = 0.
        mujoco.mj_forward(model, self.data)
        self.initial_weight = float(np.median(support))
        self.start_ball = self.data.xpos[self.fruit].copy()
        self.trace.clear()
        self.forces.clear()
        self.contacts.clear()
        self.frames.clear()
        self.sample("VISION_MEASUREMENT")
        self.stage("VISION_MEASUREMENT", "Acquire fixed-camera RGB-D; classify visible test marker and size")

    def table_force(self):
        force = 0.
        wrench = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            if set(contact.geom) == {self.table, self.ball}:
                mujoco.mj_contactForce(self.model, self.data, i, wrench)
                force += wrench[0]
        return float(force)

    def prepare_target(self):
        self.measurement, self.decision = measure_and_save(
            self.model, self.data, self.folder/"camera", self.experiment, self.top)
        write_json(self.folder/"camera"/"evaluation.json",
                   evaluate_measurement(self.model, self.data, self.measurement, self.meta))
        self.plan_from_observation()

    def plan_from_observation(self):
        if not self.decision["motion_authorized"]:
            raise RuntimeError("Vision safe stop: "+self.decision["reason"])
        if not self.initial_weight > .3:
            raise RuntimeError("Fruit failed to establish initial table support")
        measurement = self.measurement
        center = np.array(measurement["center_world_m"])
        axes = tuple(.5*measurement[k] for k in ("long_axis_m", "short_axis_m", "thickness_m"))
        self.target = GraspTarget("unknown_cultivar", tuple(center), axes, "fixed-camera RGB-D")
        direction = measurement["long_axis_world_xy"]
        yaw = np.arctan2(direction[1], direction[0])
        quat = [np.cos(yaw/2), 0., 0., np.sin(yaw/2)]
        self.planning_model = self.make_planning_model(center, axes, quat)
        self.scratch = home_data(self.planning_model)
        ref = self.reference_plan
        origin = WristIK(self.planning_model, self.wrist, ref["arm"])
        bias = np.asarray(self.args.wrist_bias)
        mount = np.array([0., 0., self.cfg["robot_mount_top_m"]])
        roll, pitch = np.deg2rad(self.args.wrist_tilt_deg)
        cx, cy, sx, sy = np.cos(roll), np.cos(pitch), np.sin(roll), np.sin(pitch)
        rotation_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        rotation_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rotation = rotation_y @ rotation_x
        origin.rotation = rotation @ origin.rotation
        wrist_to_center = origin.origin-ref["center"]-mount
        offset = center + rotation @ wrist_to_center + bias - origin.origin
        self.grasp_arm = origin.solve(offset, ref["arm"])
        self.ik = WristIK(self.planning_model, self.wrist, self.grasp_arm)
        self.open_hand = open_pose(axes)
        self.grasp_center = center
        self.start = self.data.site_xpos[self.wrist]-self.ik.origin
        self.destination = bin_centers(self.experiment)[self.decision["bin"]]
        self.move = np.r_[self.destination-center[:2], 0.]
        # The sphere calibration holds thumb MCP flexion near its upper limit.
        # Use this joint in the existing thumb synergy so a longer scan can
        # leave opposing clearance during probing and close under force feedback.
        thumb_mcp = self.model.joint("wave_left_thumb_MCP_FE").id-7
        directions = self.plan["dirs"].copy()
        thumb_gain = .90+65.*max(0., measurement["short_axis_m"]-.067)
        directions[0, thumb_mcp] = thumb_gain
        reference_pose = self.plan["qf"].copy()
        thumb_cmc = self.model.joint("wave_left_thumb_CMC_FE").id-7
        reference_pose[thumb_cmc] += self.args.thumb_cmc_bias
        self.plan = {**self.plan, "dirs": directions, "qf": reference_pose}
        # The smaller spherical release still curved the middle and ring
        # fingers into the rotated scan. Open all five calibrated synergies.
        self.release_hand = self.hand_pose(np.full(5, -.30))+self.spread
        write_json(self.folder/"grasp_target.json", dict(center_world_m=center.tolist(), axes_m=axes,
                   source=self.target.source, long_axis_world_xy=direction, wrist_bias_m=bias.tolist(),
                   destination_xy_m=self.destination.tolist(), route=self.decision, support_weight_N=self.initial_weight,
                   thumb_mcp_synergy_gain=thumb_gain, wrist_tilt_deg=self.args.wrist_tilt_deg))

    def make_planning_model(self, center, axes, quat):
        path = self.folder/"planning.xml"
        tree = ET.parse(self.folder/"grasp.xml")
        body = tree.find("./worldbody/body[@name='test_fruit']")
        geom = body.find("geom[@name='fruit_collision']")
        geom.attrib.pop("mesh")
        geom.set("type", "ellipsoid")
        geom.set("size", vector(axes))
        body.set("pos", vector(center))
        body.set("quat", vector(quat))
        home = tree.find("./keyframe/key[@name='home']")
        home.set("qpos", vector([*map(float, home.get("qpos").split()[:29]), *center, *quat]))
        tree.write(path, encoding="utf-8", xml_declaration=True)
        return mujoco.MjModel.from_xml_path(str(path))

    def size_estimate(self):
        # Effective lateral radius; longitudinal and vertical axes enter the planning proxy.
        return self.target.axes_m[1], self.target.source

    def select_preshape(self, radius):
        initial = self.original_progress
        model, data = self.planning_model, self.scratch
        data.qpos[:7] = self.grasp_arm
        progress = initial.copy()
        margins = [.016, .008, .008, .008, .006]
        for i, pad in enumerate(self.pad_ids):
            values = np.linspace(-.285, .12, 82)
            errors = []
            for value in values:
                candidate = progress.copy()
                candidate[i] = value
                data.qpos[7:29] = np.clip(self.hand_pose(candidate), self.command_lo, self.hi[7:])
                mujoco.mj_kinematics(model, data)
                gap = mujoco.mj_geomDistance(model, data, pad, self.ball, .3, None)
                errors.append(abs(gap-margins[i])+.002*abs(initial[i]-value))
            progress[i] = values[np.argmin(errors)]
        data.qpos[7:29] = np.clip(self.hand_pose(progress), self.command_lo, self.hi[7:])
        mujoco.mj_kinematics(model, data)
        regions = {}
        for digit, pad in zip(DIGITS, self.pad_ids):
            segment = np.zeros(6)
            mujoco.mj_geomDistance(model, data, pad, self.ball, .3, segment)
            regions[digit] = (segment[3:]-self.grasp_center).tolist()
        return progress, regions

    table_contact_stable = MultiFruitScene.table_contact_stable
    stable = MultiFruitScene.stable
    mode = "vision"

    def feedback_pad_gap(self, geom):
        # Previously loaded pads may briefly separate as the payload switches
        # from table to hand support. Use the current estimated gap during the
        # grasp, and the existing fast seek branch after an airborne loss.
        if self.args.reacquire and self.state in ("LIFT", "HOLD", "TRANSPORT"):
            index = self.pad_index[geom]
            if np.isfinite(self.first[index]) and self.normal[index] <= ACTIVE_N:
                return .010
        return MultiFruitScene.feedback_pad_gap(self, geom)

    def runtime_palm_gap(self):
        if self.state not in ("OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRESHAPE_AND_CLOSE"):
            return super().runtime_palm_gap()
        self.scratch.qpos[:29] = self.data.qpos[:29]
        mujoco.mj_kinematics(self.planning_model, self.scratch)
        self.palm_gap_history.append(min(self.pose_gaps(self.scratch, self.palm_colliders)))
        return float(np.median(self.palm_gap_history))

    def feedback_xy_shift(self):
        return np.zeros(2)

    def contact_wrench_center(self):
        if not hasattr(self, "target"):
            return super().contact_wrench_center()
        target = np.array(self.target.center_m)
        if self.state in ("LIFT", "HOLD", "TRANSPORT", "PLACE", "RELEASE"):
            return target+self.data.site_xpos[self.wrist]-self.ik.origin
        return target

    def height(self):
        if not hasattr(self, "collision_vertices"):
            return super().height()
        up = self.data.geom_xmat[self.ball].reshape(3, 3)[2]
        return float(self.data.geom_xpos[self.ball, 2]+np.min(self.collision_vertices@up)-self.top)

    def support_weight(self):
        return self.initial_weight

    def travel_offsets(self):
        return LIFT+[0., 0., .010], self.move, np.array([0., 0., self.args.seat_z])

    def check_workspace(self, fruit, phase):
        # Physical position is used here for fault containment and offline metrics.
        if not hasattr(self, "target"):
            return
        low = np.minimum(self.grasp_center[:2], self.destination)-.055
        high = np.maximum(self.grasp_center[:2], self.destination)+.055
        if np.any(fruit[:2] < low) or np.any(fruit[:2] > high) or self.height() < -.004:
            raise RuntimeError(f"Fruit escaped the single-object workspace at {phase}")

    def after_lift(self):
        return MultiFruitScene.after_lift(self)

    def select_load_targets(self):
        from scipy.optimize import linprog

        # The pads already supply contact points, normals and forces for the
        # tactile controller. Estimate a static five-pad support wrench around
        # the RGB-D center using an inscribed friction cone at each contact.
        center = np.asarray(self.target.center_m)
        ridges, fingers = [], []
        mu = self.args.wrench_mu
        theta = np.arange(16)*(2*np.pi/16)
        for contact in self.data.contact:
            a, b = map(int, contact.geom)
            if self.ball not in (a, b):
                continue
            pad = self.pad_index.get(b if a == self.ball else a)
            if pad is None or self.normal[pad] <= ACTIVE_N:
                continue
            frame = contact.frame.reshape(3, 3)
            normal = frame[0] if b == self.ball else -frame[0]
            force = normal + mu*(np.cos(theta[:, None])*frame[1]+np.sin(theta[:, None])*frame[2])
            ridges.extend(np.column_stack((force, 20*np.cross(contact.pos-center, force))))
            fingers.extend([pad]*len(theta))
        if not ridges:
            raise RuntimeError("No tactile contact wrench is available for load transfer")
        matrix = np.asarray(ridges).T
        membership = (np.arange(5)[:, None] == fingers).astype(float)
        cap = self.cfg["soft_force_n"]-self.args.load_target_headroom
        margin = self.args.wrench_margin
        target_floor = self.args.load_target_floor
        solution = linprog(np.ones(len(fingers)), A_eq=matrix,
                           b_eq=[0., 0., margin*self.initial_weight, 0., 0., 0.],
                           A_ub=np.vstack((membership, -membership)),
                           b_ub=np.r_[np.full(5, cap), np.full(5, -target_floor)], bounds=(0, None))
        record = dict(weight_from_table_N=self.initial_weight, wrench_safety_factor=margin,
                      friction_cone_mu=mu, per_pad_target_limit_N=cap, per_pad_target_floor_N=target_floor,
                      solver_status=solution.message,
                      initial_targets_N=self.cfg["nominal_normal_n"], targets_N=None)
        if solution.success:
            self.cfg["nominal_normal_n"] = (membership@solution.x).tolist()
            record["targets_N"] = self.cfg["nominal_normal_n"]
        write_json(self.folder/"load_profile.json", record)
        if not solution.success:
            raise RuntimeError("Measured pad geometry has no estimated support wrench under soft limits")
        self.note("load_profile", "Tactile wrench fit targets N: "+str(np.round(record["targets_N"], 3)))

    def await_event(self, timeout, dwell, hand, condition, reason):
        if self.state == "GRASP_STABLE":
            # Allow all five existing bounded force ramps to settle before
            # taking the heavier scanned fruit off its support.
            if self.args.load_adapt:
                for _ in range(round(.45/self.dt)):
                    self.tick(hand())
                self.select_load_targets()
            for _ in range(round(self.args.preload_dwell / self.dt)):
                self.tick(hand())
        return super().await_event(timeout, dwell, hand, condition, reason)

    def path(self, start, end, duration, hand, condition=None):
        if self.args.high_preshape and self.state == "PRESHAPE_AND_CLOSE" and np.linalg.norm(start-end) > .001:
            super().path(start, start, 1.85, hand, condition)
            closing_pose = hand(1.)
            return super().path(start, end, duration, lambda _: closing_pose, condition)
        if self.state == "LIFT":
            duration = self.args.lift_duration
        if self.state == "TRANSPORT":
            duration *= max(1., np.linalg.norm(self.move[:2])/.090)
        if self.state == "PLACE":
            return self.lower_to_table(start, end, hand, condition)
        if self.state == "RELEASE" and hasattr(self, "seated_offset"):
            start = end = self.seated_offset
            duration = 1.65
        return super().path(start, end, duration, hand, condition)

    def lower_to_table(self, start, end, hand, condition):
        precontact = end + np.array([0., 0., .012])
        super().path(start, precontact, 1.55, hand, condition)
        offset = precontact.copy()
        speed = .003
        for _ in range(round(.022/(speed*self.dt))):
            offset[2] -= speed*self.dt
            self.tick(hand(1.), offset)
            if condition is not None:
                condition()
            if self.trace[-1]["ball_table_normal_n"] > .20:
                break
        else:
            raise RuntimeError("No tactile table contact within the controlled placement travel")
        self.note("table_contact", "Slow descent stopped at measured support; transfer load before release")
        grasp_pose = self.data.ctrl[7:].copy()
        supported_s = 0.
        for _ in range(round(2.6/self.dt)):
            self.adjust_support_height(offset)
            self.tick(self.seating_hand(hand, grasp_pose), offset)
            if self.trace[-1]["ball_table_normal_n"] >= .94*self.initial_weight and self.table_supported():
                supported_s += self.dt
            else:
                supported_s = 0.
            if supported_s >= .104:
                self.seated_offset = offset.copy()
                return
        raise RuntimeError("Tactile placement did not transfer the estimated fruit weight to the table")

    def seating_hand(self, hand, captured):
        return captured

    def adjust_support_height(self, offset):
        error = 1.04*self.initial_weight-self.trace[-1]["ball_table_normal_n"]
        offset[2] -= self.dt * float(np.clip(.0018*error, -.002, .002))

    def transport_ready(self):
        actual_move = self.data.site_xpos[self.wrist, :2]-self.ik.origin[:2]
        return (np.linalg.norm(actual_move-self.move[:2]) < .012
                and self.height() > .040 and self.trace[-1]["ball_table_normal_n"] < .02)

    def table_supported(self):
        return (self.trace[-1]["ball_table_normal_n"] > .85*self.support_weight()
                and (self.state != "PLACE" or self.table_contact_stable(.06, .0015)))

    def released_stationary(self):
        # A curved mesh can switch between nearby support patches without
        # rolling. Use the physical body trajectory and sustained table load
        # to evaluate stationarity independently of the contact patch changes.
        count = round(.45/self.dt)
        rows = self.trace[-count:]
        if len(rows) < count or any(row["phase"] != "RETREAT" or row["tip_count"] for row in rows):
            return False
        gravity_ratio = np.array([row["ball_table_normal_n"] for row in rows])/self.initial_weight
        positions = np.array([[row[f"ball_m_{a}"] for a in "xyz"] for row in rows])
        drift_mm = 1000*float(np.linalg.norm(positions-positions[0], axis=1).max())
        self.final_rest = dict(window_s=count*self.dt, body_drift_mm=drift_mm,
                               minimum_support_ratio=float(gravity_ratio.min()),
                               mean_support_ratio=float(gravity_ratio.mean()), no_active_pad_contact=True)
        return (drift_mm <= .20 and gravity_ratio.min() > .85
                and .95 < gravity_ratio.mean() < 1.05)

    def retreat(self, seat, move):
        seat = getattr(self, "seated_offset", seat)
        high = move + np.array([0., 0., .115])
        self.path(seat, high, 1.25, lambda _: self.release_hand)
        self.path(high, high+[-.030, 0., 0.], .65, lambda u: (1.-u)*self.release_hand)

    def sample(self, phase):
        try:
            super().sample(phase)
        finally:
            if self.trace:
                bin_force, hand_force = 0., 0.
                if hasattr(self, "bin_geoms"):
                    wrench = np.zeros(6)
                    for index, contact in enumerate(self.data.contact):
                        left, right = map(int, contact.geom)
                        if left not in self.bin_geoms and right not in self.bin_geoms:
                            continue
                        other = right if left in self.bin_geoms else left
                        mujoco.mj_contactForce(self.model, self.data, index, wrench)
                        if other == self.ball:
                            bin_force += float(wrench[0])
                        elif self.hand[other] or self.arm[other]:
                            hand_force += float(wrench[0])
                self.trace[-1].update(fruit_bin_normal_n=bin_force, hand_bin_normal_n=hand_force)
        if hand_force > .04:
            raise RuntimeError(f"Hand/bin collision at {phase}, force {hand_force:.3f} N")


def save_rows(path, rows):
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def trial(args, experiment):
    # Split-hull assets need a multi-geom tactile aggregator before running this controller.
    mesh_dir, meta = load_specimen(args.specimen)
    if len(meta["collision_files"]) != 1:
        raise ValueError("The single-geom closed-loop controller requires a one-hull specimen")
    controller, plan = load_configuration()
    controller.update(soft_force_n=experiment["soft_force_n"], abort_force_n=experiment["abort_force_n"],
                      wrap_timeout_s=args.wrap_timeout, settle_timeout_s=1.1)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"trial_config.json", dict(**vars(args), controller=controller, experiment=experiment)
               | {"output": str(output), "synthetic_label": "synthetic_defect" if args.synthetic_defect else None})
    grasp = ScanGrasp.__new__(ScanGrasp)
    error = ""
    try:
        grasp.__init__(plan, output, controller, experiment, mesh_dir, meta, args)
        if args.plan_only:
            grasp.note("planned", "No motion requested for this planning diagnostic")
        else:
            grasp.execute()
    except Exception as exc:
        error = str(exc)
        (output/"exception.txt").write_text(traceback.format_exc())
        if getattr(grasp, "trace", None):
            grasp.note("failure", error)
    for name, attr in (("grasp_trajectory", "trace"), ("grasp_contact_force", "forces"),
                       ("grasp_contact_pairs", "contacts"), ("grasp_events", "events")):
        save_rows(output/(name+".csv"), getattr(grasp, attr, []))
    rows = getattr(grasp, "trace", [])
    result = dict(specimen=args.specimen, cultivar="unknown_cultivar", run_id=output.name,
                  synthetic_defect=args.synthetic_defect, error=error, samples=len(rows), passed=False,
                  route=getattr(grasp, "decision", None), final_state=rows[-1]["phase"] if rows else "LOAD")
    if hasattr(grasp, "scene_info"):
        write_json(output/"scene_geometry.json", grasp.scene_info)
    if len(rows) > 2:
        result.update(metrics(output))
        phases = {phase: [row for row in rows if row["phase"] == phase]
                  for phase in ("HOLD", "TRANSPORT", "PLACE", "RELEASE", "RETREAT")}
        hold_rows = [{**r, **{f"normal_{d}_n": r[f"ball_normal_{d}_n"] for d in DIGITS}}
                     for r in phases["HOLD"]]
        hold = evaluate_hold(hold_rows, HOLD_SECONDS, controller["slip_abort_m"], controller["abort_force_n"], .02)
        x, y = getattr(grasp, "destination", [0., 0.])
        half = np.array(experiment["bin_inner_xy_m"])/2
        footprint = world_vertices(grasp.model, grasp.data)[:, :2]
        contained = bool(np.all(np.abs(footprint-[x, y]) < half + 1e-5))
        transport = phases["TRANSPORT"]
        delivered = bool(phases["RETREAT"] and contained and not error and result["complete"])
        transport_ok = bool(transport and phases["PLACE"] and
                            min(r["ball_clearance_mm"] for r in transport) > 40. and
                            max(r["ball_table_normal_n"] for r in transport) < .02)
        failures = [error] if error else []
        failures.extend(hold["failure_reasons"])
        if not transport_ok:
            failures.append("No accepted free transport")
        if not delivered:
            failures.append("No complete release and retreat with the footprint contained in the selected bin")
        result.update(hold=hold, transport_passed=transport_ok, placement_passed=delivered,
                      final_footprint_contained=contained, final_table_support_n=rows[-1]["ball_table_normal_n"],
                      final_body_xyz_m=[rows[-1][f"ball_m_{axis}"] for axis in "xyz"],
                      final_rest=getattr(grasp, "final_rest", None),
                      failure_reasons=failures,
                      peak_fruit_bin_n=max(r["fruit_bin_normal_n"] for r in rows),
                      peak_hand_bin_n=max(r["hand_bin_normal_n"] for r in rows),
                      passed=bool(hold["passed"] and transport_ok and delivered),
                      transport_max_slip_mm=max((r["relative_slip_mm"] for r in transport), default=None),
                      place_peak_table_n=max((r["ball_table_normal_n"] for r in phases["PLACE"]), default=None))
    if error and getattr(grasp, "events", None):
        result["failure_phase"] = grasp.events[-1]["state"]
    write_json(output/"metrics.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] or (args.plan_only and not error) else 1


def measure_trials(output, experiment):
    output.mkdir(parents=True, exist_ok=False)
    for specimen in SPECIMENS:
        path = output/specimen
        path.mkdir()
        mesh, meta = load_specimen(specimen)
        surface = install_specimen(BASE_SCENE, path/"scene.xml", mesh, meta, experiment)
        model, data = open_scene(path/"scene.xml", settle_seconds=2.)
        result, decision = measure_and_save(model, data, path, experiment, surface)
        evaluation = evaluate_measurement(model, data, result, meta)
        write_json(path/"evaluation.json", evaluation)
        print(specimen, decision["bin"], evaluation, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--specimen", choices=("mango_scan_003", "mango_scan_004"))
    parser.add_argument("--measure-only", action="store_true")
    parser.add_argument("--synthetic-defect", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--wrist-bias", type=float, nargs=3, default=[0., 0., 0.])
    parser.add_argument("--wrist-tilt-deg", type=float, nargs=2, default=[0., 0.])
    parser.add_argument("--yaw-deg", type=float)
    parser.add_argument("--seat-z", type=float, default=0.)
    parser.add_argument("--wrap-timeout", type=float, default=5.0)
    parser.add_argument("--lift-duration", type=float, default=3.6)
    parser.add_argument("--preload-dwell", type=float, default=.55)
    parser.add_argument("--reacquire", action="store_true")
    parser.add_argument("--load-adapt", action="store_true")
    parser.add_argument("--high-preshape", action="store_true")
    parser.add_argument("--thumb-cmc-bias", type=float, default=0.)
    parser.add_argument("--load-target-floor", type=float, default=.42)
    parser.add_argument("--load-target-headroom", type=float, default=.24)
    parser.add_argument("--wrench-mu", type=float, default=.90)
    parser.add_argument("--wrench-margin", type=float, default=1.05)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    experiment = json.loads(args.config.read_text())
    if args.measure_only:
        measure_trials(args.output, experiment)
        return 0
    if args.specimen is None:
        parser.error("--specimen is required for a grasp run")
    if args.synthetic_defect and args.specimen != "mango_scan_004":
        parser.error("The synthetic test marker is currently specified for mango_scan_004")
    if not (0 < args.wrench_mu <= 1 and args.wrench_margin >= 1
            and .0 < args.load_target_headroom < experiment["soft_force_n"]
            and .27 < args.load_target_floor < experiment["soft_force_n"]-args.load_target_headroom):
        parser.error("Load-fit parameters must remain inside the per-finger soft limits and modeled friction")
    # Make the argparse record JSON compatible while retaining the paths used by the trial.
    args.config = str(args.config)
    return trial(args, experiment)


if __name__ == "__main__":
    raise SystemExit(main())
