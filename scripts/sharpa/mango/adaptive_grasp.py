"""Independent B/D bench for geometry-aware grasping of real mango scans."""

import argparse
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import time
import traceback
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from continuous_sorting import Episode, ROOT, save_rows
from day9_system import CONFIG, SystemEpisode, SystemGrasp, coverage_reason, load
from fruit_sorting.perception.mango_multitarget import classify_target, detect_mangoes
from fruit_sorting.perception.mango_rgbd import above_table_cloud
from fruit_sorting.simulation.fruit_models import vector
from single_scan_scene import load_specimen, write_json
from fruit_sorting.simulation.workbench_camera import capture
from grasp_roll_v2 import DIGITS, home_data

SUITE = ROOT / "configs/fruits/mango/adaptive_grasp.json"
OUTPUT = ROOT / "outputs/sharpa/mango_adaptive_grasp"


def make_config(suite, case):
    cfg = {**load(CONFIG), **load(ROOT / suite["base_config"])}
    if "reference_scene" in case:
        cfg["reference_scene"] = case["reference_scene"]
    small = deepcopy(cfg["bins"]["small"])
    small["y_m"] = cfg["bin_y_overrides_m"]["small"]
    cfg["bins"] = {"small": small}
    if case.get("long_fruit_tray"):
        cfg["bin_inner_xy_m"] = [.164, .164]
        cfg["bin_outer_x_m"] = .695 - .082  # Match the nominal tray center.
    cfg["initial_scene"] = [dict(specimen=case["specimen"], appearance="normal",
                                 xy_m=case.get("xy_m", cfg["infeed_xy_m"]),
                                 yaw_deg=case["yaw_deg"], expected_route="small")]
    # The other bins are absent in this single-target bench. Day 9 config remains untouched.
    cfg["scan_rois_world_xy_m"] = [[.405, .625, .014, .229]]
    return cfg


def fixture_decision(item, cfg, case):
    historical = classify_target(item, cfg)

    def result(ok, reason):
        return dict(bin="small" if ok else "review", motion_authorized=ok,
                    reason=reason, historical_decision=historical)

    if item["status"] != "ok":
        return result(False, item["reason"])
    uncertainty = item.get("uncertainty_m", np.nan)
    if not np.isfinite(uncertainty) or uncertainty < 0:
        return result(False, "RGB-D dimensional uncertainty unavailable")
    if item.get("appearance") != "no_obvious_test_marker":
        return result(False, "Bench requires an isolated unmarked test object")
    x, y = item["center_world_m"][:2]
    left, right, bottom, top = cfg["grasp_reach_world_xy_m"]
    if not (left <= x <= right and bottom <= y <= top):
        return result(False, "Outside the historical wrist workspace")
    if case.get("plan_only"):
        return result(False, "Workspace case: physics motion is disabled")
    diagnostic = case.get("diagnostic_width", False)
    if item["short_axis_m"] + uncertainty > cfg["max_grasp_short_axis_m"] and not diagnostic:
        return result(False, historical["reason"])
    for axis, (low, high) in cfg["grasp_envelope_m"].items():
        measured = item[axis]
        # Single-target rig assesses grasping and uses a wider tray for long fruit.
        if axis == "long_axis_m" and case.get("long_fruit_tray"):
            high = .145
        if axis == "thickness_m" and case.get("thin_fixture"):
            low = .045
        if not low <= measured <= high:
            return result(False, f"{axis} outside the isolated research fixture envelope")
    return result(True, "Fixed receiving tray; isolated width diagnostic" if diagnostic else "Fixed receiving tray")


def install_multipart(scene, mesh_dir, meta):
    """Install the original multipart meshes on one rigid body without changing contacts."""
    tree = ET.parse(scene)
    root = tree.getroot()
    body = root.find("./worldbody/body[@name='fruit_01']")
    geom = body.find("geom[@name='fruit_01_collision']")
    asset = root.find("asset")
    assets_with_prefix = [node for node in asset if node.get("name", "").startswith("mango_scan_004")]
    for node in assets_with_prefix:
        asset.remove(node)
    contact = root.find("contact")
    pair = contact.find("pair[@geom1='fruit_01_collision']")
    texture = asset.find("texture[@name='fruit_01_skin']")
    relative = lambda source: os.path.relpath(source, scene.parent)
    texture.set("file", relative(mesh_dir / "base_color.png"))
    specimen = meta["id"]
    visual_mesh = f"{specimen}_visual"
    ET.SubElement(asset, "mesh", name=visual_mesh, file=relative(mesh_dir / "visual.obj"))
    body.find("geom[@name='fruit_01_visual']").set("mesh", visual_mesh)
    for index, filename in enumerate(meta["collision_files"]):
        mesh = f"{specimen}_collision_{index}"
        ET.SubElement(asset, "mesh", name=mesh, file=relative(mesh_dir / filename))
        if index == 0:
            geom.set("mesh", mesh)
        else:
            name = f"fruit_01_collision_{index}"
            ET.SubElement(body, "geom", {**geom.attrib, "name": name, "mesh": mesh})
            ET.SubElement(contact, "pair", {**pair.attrib, "geom1": name})
    mass = meta["estimated_mass_kg"]
    inertia = np.asarray(meta["estimated_inertia_kg_m2"])
    matrix = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    body.find("inertial").attrib.update(mass=str(mass), fullinertia=vector(matrix),
                                       pos=vector(meta["estimated_center_of_mass_m"]))
    pos = list(map(float, body.get("pos").split()))
    physical_table = root.find("./worldbody/geom[@name='grasp_table']")
    top = float(physical_table.get("pos").split()[2]) + float(physical_table.get("size").split()[2])
    pos[2] = top - meta["mesh_bounds_m"][0][2] + .0004
    body.set("pos", vector(pos))
    home = root.find("./keyframe/key[@name='home']")
    qpos = home.get("qpos").split()
    qpos[29:32] = vector(pos).split()
    home.set("qpos", " ".join(qpos))
    ET.indent(tree)
    tree.write(scene, encoding="utf-8", xml_declaration=True)


class ObservedProxy:
    """Compile a scratch model with the same IDs and exclusively an RGB-D fruit proxy."""

    def make_planning_model(self, center, axes, quat):
        tree = ET.parse(self.episode.scene)
        body_name = self.model.body(self.fruit).name
        body = tree.find(f"./worldbody/body[@name='{body_name}']")
        primary = self.model.geom(self.ball).name
        for geom in body.findall("geom"):
            geom.attrib.pop("mesh", None)
            if geom.get("name") == primary:
                geom.attrib.update(type="ellipsoid", size=vector(axes))
            else:
                geom.attrib.update(type="sphere", size=".00001", contype="0", conaffinity="0", rgba="0 0 0 0")
        for pair in tree.findall("./contact/pair"):
            if pair.get("geom1", "").startswith(body_name + "_collision_"):
                tree.find("./contact").remove(pair)
        assets = tree.find("./asset")
        for node in assets.findall("mesh"):
            if node.get("name", "").startswith("mango_scan_"):
                assets.remove(node)
        body.set("pos", vector(center))
        body.set("quat", vector(quat))
        home = tree.find("./keyframe/key[@name='home']")
        qpos = home.get("qpos").split()
        offset = self.episode.qpos_address[self.fruit]
        qpos[offset:offset + 7] = vector([*center, *quat]).split()
        home.set("qpos", " ".join(qpos))
        path = self.episode.output / f"rgbd_proxy_{self.folder.name}.xml"
        tree.write(path, encoding="utf-8", xml_declaration=True)
        return mujoco.MjModel.from_xml_path(str(path))


class InstrumentedGrasp(ObservedProxy, SystemGrasp):
    def plan_from_observation(self):
        started = time.perf_counter()
        try:
            return super().plan_from_observation()
        finally:
            write_json(self.folder / "b_planning_time.json", {"wall_time_s": time.perf_counter() - started})

    def run(self):
        started = time.perf_counter()
        # LiveGrasp first plans, then opens the controller trace. The sample wrapper
        # records the cumulative wall time on that first frame, before execution.
        self.plan_wall_start = started
        try:
            return super().run()
        finally:
            if getattr(self, "plan_wall_start", None) is not None:
                self.save_planning_elapsed()

    def save_planning_elapsed(self):
        elapsed = time.perf_counter() - self.plan_wall_start
        self.plan_wall_start = None
        write_json(self.folder / "planning_wall_time.json", {"wall_time_s": elapsed})

    def sample(self, phase):
        if getattr(self, "plan_wall_start", None) is not None:
            self.save_planning_elapsed()
        try:
            return super().sample(phase)
        finally:
            if self.trace and self.trace[-1]["time_s"] == self.data.time:
                qpos, ctrl = self.data.qpos[:29], self.data.ctrl
                signed_limit = np.where(self.data.actuator_force >= 0, self.model.actuator_forcerange[:, 1],
                                        -self.model.actuator_forcerange[:, 0])
                ratio = np.abs(self.data.actuator_force) / signed_limit
                row = self.trace[-1]
                margin = np.minimum(qpos-self.lo,self.hi-qpos)
                row["minimum_arm_position_margin_rad"] = float(margin[:7].min())
                row["minimum_hand_position_margin_rad"] = float(margin[7:].min())
                row["minimum_hand_command_margin_rad"] = float(np.minimum(ctrl-self.lo,self.hi-ctrl)[7:].min())
                row["max_arm_actuator_utilization"] = float(ratio[:7].max())
                row["max_hand_actuator_utilization"] = float(ratio[7:].max())
                row["saturated_actuators"] = " ".join(self.model.actuator(int(i)).name
                                                     for i in np.flatnonzero(ratio >= .99))


class AdaptiveBench(SystemEpisode):
    def __init__(self, output, cfg, case, suite, strategy):
        self.adaptive = suite
        mesh_dir, meta = load_specimen(case["specimen"])
        parts = meta["collision_files"]
        if len(parts) > 1:
            bootstrap = deepcopy(cfg)
            bootstrap["initial_scene"][0]["specimen"] = "mango_scan_004"
            super().__init__(output, bootstrap, case, load(ROOT / suite["vision_safety_source"])["vision_safety"],
                             strategy, None)
            install_multipart(self.scene, mesh_dir, meta)
            self.config = cfg
            self.model = mujoco.MjModel.from_xml_path(str(self.scene))
            self.data = home_data(self.model)
            # Additional colliders are appended within the last body. Existing IDs retain their order.
            self.arm = np.pad(self.arm, (0, self.model.ngeom - len(self.arm)))
            self.hand = np.pad(self.hand, (0, self.model.ngeom - len(self.hand)))
            self.truth = dict(zip(self.colliders, cfg["initial_scene"], strict=True))
        else:
            super().__init__(output, cfg, case, load(ROOT / suite["vision_safety_source"])["vision_safety"],
                             strategy, None)
        self.fruit_geom_ids = {body: tuple(g for g in range(self.model.ngeom)
                                           if self.model.geom_bodyid[g] == body and
                                           self.model.geom(g).name.startswith(self.model.body(body).name + "_collision"))
                               for body in self.colliders}
        self.body_by_collider = {geom: body for body, geoms in self.fruit_geom_ids.items() for geom in geoms}
        self.cloud = np.empty((0, 3))

    def scan(self):
        self.selected = None
        self.transition("SCENE_SCAN", "Acquire fixed-camera RGB-D from the isolated infeed")
        folder = self.output / "scans" / f"scan_{len(self.scans)+1:02d}"
        rgb, depth, camera = capture(self.model, self.data, folder)
        valid = np.isfinite(depth) & (depth > 0.)
        usable = float(valid.mean()) >= self.policy["min_frame_valid_depth_fraction"]
        measurements, masks = detect_mangoes(rgb, depth, camera, self.top, self.config["scan_rois_world_xy_m"]) if usable else ([], [])
        observations = self.tracker.update(measurements)
        if not usable or len(observations) > 1 or not self.scans and not observations:
            self.evidence("RGBD_ACQUISITION", valid_fraction=float(valid.mean()), isolated_components=len(observations))
            raise RuntimeError("Invalid RGB-D view or failed isolation of the single test target")
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for item, mask in zip(observations, masks, strict=True):
            item["decision"] = fixture_decision(item, self.config, self.scenario)
            if (problem := coverage_reason(item["bbox_xyxy"], valid, self.policy["coverage_guard_pixel_margin"])):
                item["decision"].update(bin="review", motion_authorized=False, reason=problem)
            if not item["decision"]["motion_authorized"]:
                self.review[item["track_id"]] = item
                self.evidence("FIXTURE_REVIEW", observed_track_id=item["track_id"], reason=item["decision"]["reason"])
            x0, y0, x1, y1 = item["bbox_xyxy"]
            cv2.rectangle(image, (x0, y0), (x1, y1), (75, 225, 170), 2)
            if not self.scans:
                points, _ = above_table_cloud(rgb, depth, camera, self.top)
                self.cloud = points[mask]
                np.save(folder / "visible_points_world_m.npy", self.cloud)
                np.save(folder / "component_mask.npy", mask)
        cv2.imwrite(str(folder / "annotated.png"), image)
        scan = dict(time_s=float(self.data.time), folder=str(folder.relative_to(self.output)),
                    detections=observations, valid_depth_fraction=float(valid.mean()))
        self.scans.append(scan)
        write_json(folder / "decisions.json", scan)
        return [item for item in observations if item["decision"]["motion_authorized"]
                and item["track_id"] not in self.attempted and item["track_id"] not in self.delivered]

    def check_contacts(self, selected=None):
        if len(self.body_by_collider) == 1:
            return super().check_contacts(selected)
        # Collapse identity by free body, never by Euclidean distance between contacts.
        contacts = self.body_by_collider
        forbidden = set(contacts) - set(self.fruit_geom_ids.get(selected, ()))
        forbidden.update(self.bin_geoms)
        forbidden.add(self.table)
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            a, b = map(int, contact.geom)
            if a in contacts and b in contacts and contacts[a] != contacts[b]:
                reason = "Fruit-to-fruit contact"
            elif self.arm[a] or self.arm[b]:
                reason = "Arm contact"
            elif self.hand[a] and b in forbidden or self.hand[b] and a in forbidden:
                reason = "Hand contact with workcell or other fruit"
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            if wrench[0] > .04 or contact.dist < -.00005:
                geoms = [self.model.geom(g).name or str(g) for g in (a, b)]
                self.collisions.append(dict(time_s=float(self.data.time), phase=self.state, reason=reason,
                                            geoms=geoms, force_n=float(wrench[0]), gap_m=float(contact.dist)))
                raise RuntimeError(f"{reason}: {geoms} / {wrench[0]:.3f} N")

    def create_grasp(self, body, target, folder):
        return self.grasp_type(body)(self, body, target, folder)

    def grasp_type(self, body):
        multipart = len(self.fruit_geom_ids[body]) > 1
        if multipart:
            from adaptive_collision import MultipartGraspMixin

            class GraspBase(MultipartGraspMixin, InstrumentedGrasp):
                pass
        else:
            GraspBase = InstrumentedGrasp
        if self.strategy == "B":
            return GraspBase

        from adaptive_control import AdaptiveControlMixin

        class AdaptiveGrasp(AdaptiveControlMixin, GraspBase):
            def select_preshape(self, radius):
                from adaptive_planner import adaptive_preshape
                return adaptive_preshape(self, radius)

            def plan_from_observation(self):
                from adaptive_planner import plan_adaptive
                try:
                    return plan_adaptive(self, self.measurement, self.episode.cloud, self.episode.adaptive["planner"])
                except RuntimeError as exc:
                    self.episode.evidence("ADAPTIVE_CANDIDATE_REJECTED", reason=str(exc))
                    raise

        return AdaptiveGrasp

    def evaluate_workspace(self):
        if not self.scans or not self.scans[0]["detections"]:
            raise RuntimeError("Workspace case lacks a valid RGB-D observation")
        observation, = self.scans[0]["detections"]
        if observation["status"] != "ok":
            raise RuntimeError("Workspace case failed RGB-D measurement")
        body, error = self.bind(observation)
        folder = self.output / "workspace"
        folder.mkdir()
        # Only the scratch planner is called. No controller ticks are issued after this binding.
        planning = {**observation, "decision": {"bin": "small", "motion_authorized": True,
                                              "reason": "Scratch-only workbench feasibility evaluation"}}
        grasp = self.create_grasp(body, planning, folder)
        reason = None
        started = time.perf_counter()
        try:
            grasp.plan_from_observation()
        except RuntimeError as exc:
            reason = str(exc)
        write_json(folder / "workspace.json", dict(motion_authorized=False, planning_error=reason,
                   association_error_mm=1000*error, wall_time_s=time.perf_counter() - started))


def consecutive_spans(mask, required):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in zip(changes[::2], changes[1::2]) if b-a >= required]


def file_sha(path):
    with Path(path).open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def scene_fingerprints(path):
    assets = {}
    for node in ET.parse(path).iter():
        for attr, value in node.attrib.items():
            if attr.startswith("file"):
                asset = (path.parent / value).resolve(strict=True)
                assets[asset.relative_to(ROOT).as_posix() if asset.is_relative_to(ROOT) else str(asset)] = file_sha(asset)
    return assets


def manifest(episode, cfg_path, strategy):
    model, case = episode.model, episode.scenario
    run = episode.output
    body, = episode.colliders
    geometry = episode.fruit_geom_ids[body]
    paths = [Path(__file__), Path(__file__).with_name("continuous_sorting.py"),
             Path(__file__).with_name("day9_system.py"), Path(__file__).with_name("single_scan_grasp.py")]
    if strategy == "D":
        paths.extend(Path(__file__).with_name(name) for name in ("adaptive_planner.py", "adaptive_control.py"))
    if len(geometry) > 1:
        paths.append(Path(__file__).with_name("adaptive_collision.py"))
    write_json(run / "manifest.json", dict(
        case=case, strategy=strategy, seed=case["seed"], model_nu=model.nu, tactile_sensors=len(episode.sensors),
        gravity_m_s2=model.opt.gravity.tolist(), step_s=model.opt.timestep,
        initial_qpos=episode.data.qpos.tolist(), initial_ctrl=episode.data.ctrl.tolist(),
        mass_kg=float(model.body_mass[body]), inertia_kg_m2=model.body_inertia[body].tolist(),
        friction_pad_fruit=[model.geom_friction[i].tolist() for i in geometry],
        explicit_pair_friction=model.pair_friction.tolist(), collision_geoms=list(geometry),
        force_limits_n=[episode.config["soft_force_n"],episode.config["abort_force_n"]],
        scene_sha256=file_sha(episode.scene), scene_assets=scene_fingerprints(episode.scene),
        protocol_sha256=file_sha(cfg_path), code_sha256={path.name: file_sha(path) for path in paths if path.is_file()}))


def execute(output, cfg_path, case_id, strategy, *, case_overrides=None, bench_factory=AdaptiveBench):
    suite = load(cfg_path)
    case = next(case for case in suite["cases"] if case["id"] == case_id)
    case = {**case, **(case_overrides or {})}
    config = make_config(suite, case)
    output = (output / case_id / strategy).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(case["seed"])
    np.random.seed(case["seed"])
    write_json(output / "experiment_config.json", config)
    bench = bench_factory(output, config, case, suite, strategy)
    manifest(bench, cfg_path, strategy)
    observe = bool(case.get("plan_only"))
    error, phase = "", None
    try:
        Episode.run(bench, observe_only=observe)
        if observe:
            bench.evaluate_workspace()
    except (RuntimeError, ValueError, ImportError, AssertionError) as exc:
        error = str(exc)
        phase = bench.events[-1]["phase"] if bench.events else None
        if bench.safety_evidence and bench.safety_evidence[-1]["code"] in ("PLAN_FAILURE","ADAPTIVE_CANDIDATE_REJECTED"):
            phase = "PLAN"
        bench.transition("SAFE_STOP", error, trigger_phase=phase)
        (output / "exception.txt").write_text(traceback.format_exc())
    ok = bench.finish(error, observe)
    if not observe and not bench.attempted and not error:
        phase = "RGBD_GATE"
    write_json(output / "outcome.json", dict(passed=bool(ok), observe_only=observe, error=error,
               failure_phase=phase, safety=bench.safety_evidence, delivered=list(bench.delivered),
               review_tracks=list(bench.review), attempted=list(bench.attempted)))
    planned = observe and (output / "workspace/workspace.json").is_file()
    return int(not ok and not planned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "runs")
    parser.add_argument("--config", type=Path, default=SUITE)
    parser.add_argument("--case", required=True)
    parser.add_argument("--strategy", choices=("B", "D"), required=True)
    args = parser.parse_args()
    if args.strategy == "B" and args.case == "scan001_workspace":
        parser.error("Scan 001 is a D workspace-only evaluation.")
    raise SystemExit(execute(args.output, args.config, args.case, args.strategy))


if __name__ == "__main__":
    main()
