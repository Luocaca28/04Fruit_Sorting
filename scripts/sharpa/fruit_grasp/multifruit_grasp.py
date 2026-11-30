"""Run the shared tactile grasp with either explicit ground truth or RGB-D targets."""
import argparse
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from day3_hold import HOLD_SECONDS, HoldScene, evaluate_hold
from fruit_sorting.control.fruit_grasp import open_pose, travel_offsets
from fruit_sorting.planning.grasp_target import GraspTarget, vision_target
from fruit_sorting.simulation.fruit_models import add_fruit_properties, catalog, physical_parameters, set_shape
from grasp_humanlike import metrics
from grasp_roll_v2 import ACTIVE_N, DIGITS, HERE, LIFT, MOVE, OUT, SEAT, WristIK, ease, home_data, mujoco, write_rows
from workbench_presentation import TABLE_CENTER, TABLE_SIZE, THICKNESS
from grasp_approach_scene import fmt

ROOT = OUT/"day4_day5_combined"
COLLISION_KEYS = ("hand_self_normal_n", "hand_table_normal_n", "ball_nonpad_normal_n")


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")


def load_configuration():
    cfg = json.loads((HERE/"humanlike_config.json").read_text())
    cfg.update(json.loads((HERE/"approach_scene_config.json").read_text()))
    cfg.update(table_size_m=TABLE_SIZE, table_center_xy_m=TABLE_CENTER, table_thickness_m=THICKNESS)
    plan = {key: np.asarray(value) for key, value in json.loads((HERE/"grasp_plan.json").read_text()).items()}
    return cfg, plan


def add_observer(tree):
    # RGB-D is only required when adding the camera or acquiring perception.
    from fruit_sorting.simulation.workbench_camera import add_camera
    add_camera(tree)


def set_physical_fruit(tree, label, spec, xy, table_z):
    body = tree.find("./worldbody/body[@name='test_fruit']")
    add_fruit_properties(body, body.find("geom"), label, spec)
    center = [*xy, table_z+spec["axes_m"][2]+.00003]
    body.set("pos", fmt(center))
    key = tree.find("./keyframe/key[@name='home']")
    qpos = key.get("qpos").split()
    qpos[29:32] = fmt(center).split()
    key.set("qpos", " ".join(qpos))
    pair = tree.find("./contact/pair[@geom1='fruit_collision']")
    pair.set("friction", fmt(spec["table_friction"]))


def observe(model, data, folder, top):
    from fruit_sorting.perception.rgbd import detect
    from fruit_sorting.simulation.workbench_camera import annotate, capture
    rgb, depth, camera = capture(model, data, folder)
    output = detect(rgb, depth, camera, top)
    annotate(rgb, output["detections"], folder/"annotated.png")
    save_json(folder/"detections.json", output)
    return output


class MultiFruitScene(HoldScene):
    def __init__(self, plan, folder, cfg, label, mode, xy=None):
        self.fruit_label, self.mode, self.xy = label, mode, xy
        self.spec = catalog()[label]
        self.palm_gap_history = deque(maxlen=5)
        self.reference_plan = plan
        self.limits_catalog = catalog()
        super().__init__(plan, folder, cfg)

    def configure_scene(self, plan):
        super().configure_scene(plan)
        path = self.folder/"grasp.xml"
        tree = ET.parse(path)
        xy = plan["center"][:2] if self.xy is None else self.xy
        set_physical_fruit(tree, self.fruit_label, self.spec, xy, self.top)
        add_observer(tree)
        tree.write(path, encoding="utf-8", xml_declaration=True)
        pad_names = [self.model.geom(index).name for index in self.pad_ids]
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.ball = self.model.geom("fruit_collision").id
        self.table = self.model.geom("grasp_table").id
        self.pad_ids = [self.model.geom(name).id for name in pad_names]
        self.pad_index = {index: digit for digit, index in enumerate(self.pad_ids)}
        names = [self.model.body(int(body)).name for body in self.model.geom_bodyid]
        self.hand = np.array([name.startswith("wave_") for name in names])
        self.arm = np.array([name.startswith("link") for name in names])
        self.data = home_data(self.model)
        self.mass = float(self.model.body_mass[self.fruit])
        self.start_ball = self.data.xpos[self.fruit].copy()
        save_json(self.folder/"fruit_parameters.json", physical_parameters(self.spec))

    def get_target(self):
        if self.mode == "vision":
            observations = observe(self.model, self.data, self.folder/"camera", self.top)
            return vision_target(observations)
        return GraspTarget(self.fruit_label, tuple(self.start_ball), tuple(self.spec["axes_m"]), "ground_truth")

    def prepare_target(self):
        target = self.get_target()
        self.target = target
        save_json(self.folder/"grasp_target.json", asdict(target))
        limits = self.limits_catalog[target.label]
        for key in ("soft_force_n", "abort_force_n"):
            self.cfg[key] = limits[key]
        if self.mode == "vision":
            self.cfg["wrap_timeout_s"] = limits.get("vision_wrap_timeout_s", 4.2)
        self.cfg["settle_timeout_s"] = limits.get("settle_timeout_s", .45)
        self.open_hand = open_pose(target.axes_m)

        # The planning collision model contains the observed shape and position.
        # The live model keeps its original, free body and all contact dynamics.
        path = self.folder/"planning.xml"
        tree = ET.parse(self.folder/"grasp.xml")
        body = tree.find("./worldbody/body[@name='test_fruit']")
        set_shape(body.find("geom"), target.axes_m)
        body.set("pos", fmt(target.center_m))
        key = tree.find("./keyframe/key[@name='home']")
        qpos = key.get("qpos").split()
        qpos[29:32] = fmt(target.center_m).split()
        key.set("qpos", " ".join(qpos))
        tree.write(path, encoding="utf-8", xml_declaration=True)
        self.planning_model = mujoco.MjModel.from_xml_path(str(path))
        self.scratch = home_data(self.planning_model)
        ref = self.reference_plan
        origin = WristIK(self.planning_model, self.wrist, ref["arm"])
        displacement = np.asarray(target.center_m)-ref["center"]-[0., 0., self.cfg["robot_mount_top_m"]]
        self.grasp_arm = origin.solve(displacement, ref["arm"])
        self.ik = WristIK(self.planning_model, self.wrist, self.grasp_arm)
        self.grasp_center = np.asarray(target.center_m)
        self.start = self.data.site_xpos[self.wrist]-self.ik.origin
        self.plan = {**self.plan, "center": self.grasp_center + MOVE/2}

    def contact_wrench_center(self):
        if self.mode != "vision" or not hasattr(self, "target"):
            return super().contact_wrench_center()
        target = np.asarray(self.target.center_m)
        if self.state in ("LIFT", "HOLD", "TRANSPORT", "PLACE", "RELEASE"):
            return target + self.data.site_xpos[self.wrist] - self.ik.origin
        return target

    def feedback_xy_shift(self):
        # Fixed camera supplies a pregrasp observation. During motion there is
        # no live XY estimate, so use only per-pad force and wrench feedback.
        if self.mode == "vision":
            return np.zeros(2)
        shift = super().feedback_xy_shift()
        if hasattr(self, "carry_wrist_xy"):
            shift -= self.data.site_xpos[self.wrist, :2] - self.carry_wrist_xy
        return shift

    def stage(self, name, reason):
        if name == "LIFT":
            self.carry_wrist_xy = self.data.site_xpos[self.wrist, :2].copy()
        super().stage(name, reason)

    def feedback_pad_gap(self, geom):
        if self.mode != "vision":
            return super().feedback_pad_gap(geom)
        if self.state not in ("PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE"):
            return .002  # Conservative seek rate while carried and occluded.
        self.scratch.qpos[:29] = self.data.qpos[:29]
        mujoco.mj_kinematics(self.planning_model, self.scratch)
        return mujoco.mj_geomDistance(self.planning_model, self.scratch, geom, self.ball, .12, None)

    def check_workspace(self, fruit, phase):
        if self.mode != "vision":
            super().check_workspace(fruit, phase)

    def check_probe_displacement(self):
        if self.mode != "vision":
            super().check_probe_displacement()

    def runtime_palm_gap(self):
        if self.mode != "vision" or self.state not in (
                "OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRESHAPE_AND_CLOSE"):
            return super().runtime_palm_gap()
        self.scratch.qpos[:29] = self.data.qpos[:29]
        mujoco.mj_kinematics(self.planning_model, self.scratch)
        # Reject sustained close approaches. Ellipsoid/mesh distance can emit
        # isolated zero spikes even as the adjacent samples stay separated.
        self.palm_gap_history.append(min(self.pose_gaps(self.scratch, self.palm_colliders)))
        return float(np.median(self.palm_gap_history))

    def stable(self):
        if self.mode != "vision":
            return super().stable()
        n = round(.13/self.dt)
        rows = self.trace[-n:]
        if len(rows) < n or min(self.normal) <= .27 or any(row["tip_count"] != 5 for row in rows):
            return False
        forces = np.array([[row[f"ball_normal_{digit}_n"] for digit in DIGITS] for row in rows])
        if np.max(np.ptp(forces, axis=0)) > .16:
            return False
        normals = np.zeros((5, 3))
        for contact in self.data.contact:
            a, b = map(int, contact.geom)
            if a == self.ball and b in self.pad_index:
                normals[self.pad_index[b]] += contact.frame[:3]
            elif b == self.ball and a in self.pad_index:
                normals[self.pad_index[a]] -= contact.frame[:3]
        magnitudes = np.linalg.norm(normals, axis=1)
        return bool(np.all(magnitudes > 0) and np.min(
            (normals[1:]@normals[0])/(magnitudes[1:]*magnitudes[0])) < -.4)

    def alive_in_grasp(self):
        if self.mode != "vision":
            return super().alive_in_grasp()
        n = round(.030/self.dt)
        recent = self.trace[-n:]
        if len(recent) == n and all(r["ball_table_normal_n"] < .02 and r["tip_count"] < 3
                                    for r in recent):
            raise RuntimeError(f"Sustained loss of tactile support in {self.state}")

    def hold_clearance_mm(self):
        if self.mode != "vision":
            return super().hold_clearance_mm()
        z_motion = self.data.site_xpos[self.wrist, 2] - self.ik.origin[2]
        seated_bottom = self.target.center_m[2] - self.target.axes_m[2] - self.top
        return 1000 * (z_motion + seated_bottom)

    def lift_ready(self):
        if self.mode != "vision":
            return super().lift_ready()
        return (self.hold_clearance_mm() > 42. and self.trace[-1]["ball_table_normal_n"] < .02
                and np.count_nonzero(self.normal > ACTIVE_N) == 5)

    def transport_ready(self):
        if self.mode != "vision":
            return super().transport_ready()
        return (self.data.site_xpos[self.wrist, 0]-self.carry_wrist_xy[0] >= .080
                and self.hold_clearance_mm() > 40.
                and self.trace[-1]["ball_table_normal_n"] < .02
                and np.count_nonzero(self.normal > ACTIVE_N) == 5)

    def support_weight(self):
        if self.mode != "vision":
            return super().support_weight()
        return self.limits_catalog[self.target.label]["mass_kg"] * 9.81

    def table_contact_stable(self, window_s, max_range_m):
        # The virtual table measurement is the force-weighted XY center of pressure.
        start = self.trace[-1]["time_s"] - window_s
        samples = {}
        support_pair = {self.label(self.table), self.label(self.ball)}
        for row in reversed(self.contacts):
            if row["time_s"] < start:
                break
            if ({row["geom_a"], row["geom_b"]} == support_pair
                    and row["normal_n"] > 0.):
                weight = row["normal_n"]
                xy = np.array([row[f"point_m_{axis}"] for axis in "xy"])
                moment, total = samples.get(row["time_s"], (np.zeros(2), 0.))
                samples[row["time_s"]] = (moment+weight*xy, total+weight)
        if len(samples) < round(window_s/self.dt)-2:
            return False
        xy = [moment/total for moment, total in samples.values()]
        return np.linalg.norm(np.ptp(xy, axis=0)) < max_range_m

    def table_supported(self):
        if self.mode != "vision":
            return super().table_supported()
        return (self.trace[-1]["ball_table_normal_n"] > .85*self.support_weight()
                and (self.state != "PLACE" or self.table_contact_stable(.06, .00024)))

    def released_stationary(self):
        if self.mode != "vision":
            return super().released_stationary()
        return (not np.any(self.normal > ACTIVE_N) and self.table_supported()
                and self.table_contact_stable(.12, .000035))

    def retreat(self, seat, move):
        offset = self.limits_catalog[self.target.label].get("retreat_clearance_xyz_m")
        if offset is None:
            return super().retreat(seat, move)
        high = move + offset
        self.path(seat, high, .85, lambda _: self.release_hand)
        self.path(high, move + [0., -.045, .115], .80, lambda u: (1-ease(u))*self.release_hand)

    def height(self):
        geom = self.model.geom_size[self.ball]
        if self.model.geom_type[self.ball] == mujoco.mjtGeom.mjGEOM_SPHERE:
            extent = geom[0]
        else:
            extent = np.linalg.norm(self.data.geom_xmat[self.ball].reshape(3, 3)[2]*geom)
        return self.data.geom_xpos[self.ball, 2]-extent-self.top

    def size_estimate(self):
        return max(self.target.axes_m[:2]), self.target.source

    def travel_offsets(self):
        return travel_offsets(self.target.axes_m, LIFT, MOVE, SEAT)

    def after_lift(self, reason="Fixed wrist target, independent five-finger force feedback"):
        lift, _, _ = self.travel_offsets()
        self.stage("HOLD", reason)
        self.hold_wrist_pos = self.data.site_xpos[self.wrist].copy()
        self.hold_wrist_rot = self.data.site_xmat[self.wrist].reshape(3, 3).copy()
        for _ in range(round(HOLD_SECONDS/self.dt)):
            self.tick(self.wrap_hand(), lift)
            self.alive_in_grasp()
            self.check_hold()


def run(label, mode, folder, xy):
    cfg, plan = load_configuration()
    folder.mkdir(parents=True, exist_ok=False)
    grasp = None
    try:
        grasp = MultiFruitScene(plan, folder, cfg, label, mode, xy)
        grasp.execute()
    except (RuntimeError, ValueError) as exc:
        if grasp is None:
            result = dict(fruit=label, mode=mode, passed=False, error=str(exc), physics_samples=0)
            save_json(folder/"metrics.json", result)
            return result
        grasp.note("failure", str(exc))
    for name, rows in (("grasp_events", grasp.events), ("grasp_contact_force", grasp.forces),
                       ("grasp_contact_pairs", grasp.contacts), ("grasp_trajectory", grasp.trace)):
        # Legacy early safety exits can leave the last contact row partially populated.
        if rows:
            fields = dict.fromkeys(key for row in rows for key in row)
            rows = [{key: row.get(key, "") for key in fields} for row in rows]
        write_rows(folder/(name+".csv"), rows)
    save_json(folder/"scene_geometry.json", grasp.scene_info)
    result = metrics(folder)
    phases = {name: [r for r in grasp.trace if r["phase"] == name]
              for name in ("TRANSPORT", "PLACE", "RELEASE", "RETREAT")}
    hold_rows = [{**r, **{f"normal_{d}_n": r[f"ball_normal_{d}_n"] for d in DIGITS}}
                 for r in grasp.trace if r["phase"] == "HOLD"]
    hold = evaluate_hold(hold_rows, HOLD_SECONDS, cfg["slip_abort_m"], cfg["abort_force_n"], .02)
    def peak(phase, field):
        return max((float(r[field]) for r in phases[phase]), default=None)
    transport_clearances = [float(r["ball_clearance_mm"]) for r in phases["TRANSPORT"]]
    collision = {key: max(float(r[key]) for r in grasp.trace) for key in COLLISION_KEYS}
    transport_ok = bool(phases["PLACE"] and min(transport_clearances, default=0.) > 40.
                        and peak("TRANSPORT", "ball_table_normal_n") < .02)
    travel = phases["TRANSPORT"]
    if transport_ok:
        transport_ok = (float(travel[-1]["ball_m_x"])-float(grasp.start_ball[0]) >= .080
                        and peak("TRANSPORT", "relative_slip_mm") <= 1000*cfg["slip_abort_m"])
    place_ok = bool(result["complete"] and phases["RETREAT"] and
                    grasp.trace[-1]["sphere_speed_m_s"] < .0005 and
                    abs(grasp.trace[-1]["ball_clearance_mm"]) < 1. and
                    grasp.trace[-1]["ball_table_normal_n"] > .85*grasp.mass*9.81)
    failures = list(hold["failure_reasons"])
    if not transport_ok:
        failures.append("Transport did not meet isolated clearance/support acceptance")
    if not place_ok:
        failures.append("Supported placement and release did not complete")
    if max(collision.values()) > 1e-6:
        failures.append("Abnormal contact force recorded")
    if any(r["ball_clearance_mm"] < -4. for r in grasp.trace):
        failures.append("Offline validation: fruit dropped below the bench surface")
    if result["error"]:
        failures.insert(0, result["error"])
    retreat_peak = max((float(r[f"ball_normal_{digit}_n"]) for r in phases["RETREAT"]
                        for digit in DIGITS), default=None)
    result.update(fruit=label, mode=mode, run_id=folder.name, passed=not failures, hold=hold,
                  retreat_peak_pad_n=retreat_peak,
                  failure_reasons=failures, transport_passed=transport_ok, placement_passed=place_ok,
                  transport_max_slip_mm=peak("TRANSPORT", "relative_slip_mm"),
                  place_peak_table_n=peak("PLACE", "ball_table_normal_n"), collisions_n=collision,
                  target=asdict(grasp.target))
    save_json(folder/"metrics.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fruit", required=True, choices=catalog())
    parser.add_argument("--mode", choices=("ground_truth", "vision"), default="ground_truth")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xy", nargs=2, type=float)
    args = parser.parse_args()
    result = run(args.fruit, args.mode, args.output, args.xy)
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
