"""Run successive RGB-D-guided grasps in a single live MuJoCo workcell."""

import argparse
from collections import deque
import json
from pathlib import Path
from types import SimpleNamespace
import traceback
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np

from fruit_sorting.perception.mango_multitarget import MangoTracker, classify_target, detect_mangoes
from fruit_sorting.simulation.fruit_models import ROOT, vector
from fruit_sorting.simulation.workbench_camera import capture

from continuous_scene import make_scene
from single_scan_grasp import (
    CONFIG, DIGITS, HOLD_SECONDS, ScanGrasp, bin_centers, evaluate_hold, home_data,
    load_configuration, save_rows, world_vertices, write_json,
)
from grasp_approach_scene import RADIUS
from grasp_roll_v2 import SceneBuilder, ease
from humanlike_math import motion_limited

DAY6_CONFIG = ROOT / "configs/fruits/mango/day6_continuous.json"
APPROACH_PHASES = {"OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRESHAPE_AND_CLOSE"}
GRASP_PHASES = {"PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE"}


class LiveGrasp(ScanGrasp):
    """Bind the existing tactile controller to the current live model and data."""

    def __init__(self, episode, body, observation, folder):
        self.episode = episode
        self.folder = folder
        self.model, self.data = episode.model, episode.data
        self.top, self.table = episode.top, episode.table
        self.fruit, self.ball = body, episode.colliders[body]
        self.measurement, self.decision = observation, observation["decision"]
        self.experiment = episode.config
        self.args = SimpleNamespace(wrist_bias=[0., 0., .001], wrist_tilt_deg=[0., 0.],
                                    wrap_timeout=5., seat_z=0., lift_duration=3.6,
                                    preload_dwell=.55, reacquire=True, load_adapt=False,
                                    high_preshape=False, thumb_cmc_bias=0.)
        cfg, self.reference_plan = load_configuration()
        cfg.update(soft_force_n=self.experiment["soft_force_n"], abort_force_n=self.experiment["abort_force_n"],
                   wrap_timeout_s=self.args.wrap_timeout, settle_timeout_s=1.1)
        self.plan = self.reference_plan
        self.initialize_motion(cfg)
        model = self.model
        self.wrist = model.site("wave_wrist_site").id
        self.pad_ids = episode.pads
        self.sensor_ids = episode.sensors
        self.pad_index = {geom: index for index, geom in enumerate(self.pad_ids)}
        self.arm, self.hand, self.bin_geoms = episode.arm, episode.hand, episode.bin_geoms
        self.initialize_feedback()
        self.original_progress = self.progress.copy()
        self.hand_colliders = np.flatnonzero(self.hand & (model.geom_contype != 0))
        self.palm_colliders = [g for g in self.hand_colliders if model.geom(g).name.startswith("wave_palm")]
        mesh = model.geom_dataid[self.ball]
        start = model.mesh_vertadr[mesh]
        self.collision_vertices = np.asarray(model.mesh_vert[start:start+model.mesh_vertnum[mesh]], dtype=float)
        self.palm_gap_history = deque(maxlen=5)
        self.initial_weight = episode.settled_support[body]
        self.state = "TARGET_SELECT"
        self.estimated_radius = None
        self.calibrated_radius = RADIUS

    def make_planning_model(self, center, axes, quat):
        """Replace the tracked target by its estimated shape in a scratch-only model."""
        tree = ET.parse(self.episode.scene)
        name = self.model.body(self.fruit).name
        body = tree.find(f"./worldbody/body[@name='{name}']")
        geom = body.find(f"geom[@name='{self.model.geom(self.ball).name}']")
        geom.attrib.pop("mesh")
        geom.attrib.update(type="ellipsoid", size=vector(axes))
        body.attrib.update(pos=vector(center), quat=vector(quat))
        home = tree.find("./keyframe/key[@name='home']")
        qpos = home.get("qpos").split()
        adr = self.model.jnt_qposadr[self.model.body_jntadr[self.fruit]]
        qpos[adr:adr+7] = vector([*center, *quat]).split()
        home.set("qpos", " ".join(qpos))
        xml = ET.tostring(tree.getroot(), encoding="unicode")
        # Loading by path resolves the existing robot and scan files from the scene folder.
        path = self.episode.output / f"planning_track_{self.measurement['track_id']:02d}.xml"
        path.write_text(xml)
        return mujoco.MjModel.from_xml_path(str(path))

    def run(self):
        self.plan_from_observation()
        self.hover, self.scene_info = self.plan_hover()
        write_json(self.folder / "planned_geometry.json", self.scene_info)
        self.scene_ready = True
        # Seed the per-grasp controller trace at the live time. The episode
        # recorder already contains this physics frame.
        self.state = "OPEN_APPROACH"
        self.sample(self.state)
        self.execute()

    def stage(self, name, reason):
        super().stage(name, reason)
        state = ("APPROACH" if name in APPROACH_PHASES else "GRASP" if name in GRASP_PHASES
                 else {"TRANSPORT": "TRANSPORT_TO_BIN", "RETREAT": "RELEASE"}.get(name, name))
        self.episode.transition(state, reason, phase=name)

    def sample(self, phase):
        try:
            super().sample(phase)
        except RuntimeError as original:
            try:
                self.episode.check_contacts(self.fruit)
            except RuntimeError as collision:
                raise original from collision
            raise
        else:
            self.episode.check_contacts(self.fruit)
        finally:
            if self.trace:
                self.episode.record(self.trace[-1], self.fruit)

    def await_event(self, timeout, dwell, hand, condition, reason):
        if self.state != "PLACE":
            return super().await_event(timeout, dwell, hand, condition, reason)
        # Maintain the existing measured-support servo while confirming the
        # load transfer. Holding a static wrist here can unload the table.
        offset = self.seated_offset.copy()
        valid = 0.
        for _ in range(round(timeout/self.dt)):
            self.adjust_support_height(offset)
            self.tick(hand(), offset)
            self.alive_in_grasp()
            valid = valid+self.dt if condition() else 0.
            if valid >= dwell:
                self.seated_offset = offset
                return
        raise RuntimeError(f"PLACE timed out before {reason} under support feedback")

    def return_home(self):
        self.state = "RETURN_HOME"
        self.episode.transition(self.state, "Withdrawn above bin; bounded joint-space return")
        start = self.data.ctrl.copy()
        home = self.model.key("home").ctrl
        steps = round(self.experiment["standby_return_s"] / self.dt)
        for step in range(1, steps+1):
            goal = start + ease(step/steps)*(home-start)
            limited, self.command_velocity = motion_limited(
                self.data.ctrl, goal, self.command_velocity, self.dt, self.command_speed, self.command_accel)
            self.step(self.state, limited)
        error = float(np.max(np.abs(self.data.qpos[:29]-home)))
        if error > .030:
            raise RuntimeError(f"Home return joint error {error:.4f} rad")

    def save(self, error):
        for name, rows in (("trajectory", self.trace), ("finger_forces", self.forces),
                           ("contact_pairs", self.contacts), ("events", self.events)):
            save_rows(self.folder / f"{name}.csv", rows)
        hold_rows = [{**r, **{f"normal_{d}_n": r[f"ball_normal_{d}_n"] for d in DIGITS}}
                     for r in self.trace if r["phase"] == "HOLD"]
        hold = evaluate_hold(hold_rows, HOLD_SECONDS, self.cfg["slip_abort_m"],
                             self.cfg["abort_force_n"], .02)
        transport = [row for row in self.trace if row["phase"] == "TRANSPORT"]
        place = [row for row in self.trace if row["phase"] == "PLACE"]
        accepted_transport = bool(transport and place
                                  and min(row["ball_clearance_mm"] for row in transport) > 40.
                                  and max(row["ball_table_normal_n"] for row in transport) < .02)
        metrics = dict(track_id=self.measurement["track_id"], body_id=int(self.fruit),
                       decision=self.decision, error=error, failure_phase=self.state if error else None,
                       hold=hold, transport_passed=accepted_transport,
                       transport_max_slip_mm=max((row["relative_slip_mm"] for row in transport), default=None),
                       place_peak_table_n=max((row["ball_table_normal_n"] for row in place), default=None),
                       peak_normal_n={d: max((row[f"ball_normal_{d}_n"] for row in self.trace), default=None)
                                      for d in DIGITS},
                       peak_touch_n={d: max((row[f"touch_{d}_n"] for row in self.trace), default=None)
                                     for d in DIGITS},
                       bin_force_peak_n=max((r.get("hand_bin_normal_n", 0.) for r in self.trace), default=0.),
                       final_rest=getattr(self, "final_rest", None))
        write_json(self.folder / "metrics.json", metrics)
        return metrics


class Episode:
    def __init__(self, output, config):
        self.output, self.config = output, config
        self.scene, self.top, names = make_scene(output, config)
        self.model = model = mujoco.MjModel.from_xml_path(str(self.scene))
        self.data = home_data(model)
        self.colliders = {model.body(name).id: model.geom(f"{name}_collision").id for name in names}
        self.visuals = {model.body(name).id: f"{name}_visual" for name in names}
        self.body_by_collider = {geom: body for body, geom in self.colliders.items()}
        self.qpos_address = {body: model.jnt_qposadr[model.body_jntadr[body]] for body in self.colliders}
        # Specimen names and expected routes are retained solely for offline scoring.
        self.truth = dict(zip(self.colliders, config["initial_scene"]))
        self.dt = model.opt.timestep
        body_names = [model.body(int(i)).name for i in model.geom_bodyid]
        self.arm = np.array([name.startswith("link") for name in body_names])
        self.hand = np.array([name.startswith("wave_") for name in body_names])
        builder = SceneBuilder()
        self.pads = [model.geom(tip.collider).id for tip in builder.tips.values()]
        self.sensors = [model.sensor(tip.sensor).adr[0] for tip in builder.tips.values()]
        self.table = model.geom("grasp_table").id
        self.bin_geoms = {i for i in range(model.ngeom) if model.geom(i).name.startswith("bin_")}
        assert model.nu == 29 and model.nq == 29 + 7*len(names) and len(self.sensors) == 5
        self.support = {body: deque(maxlen=round(.45/self.dt)) for body in self.colliders}
        self.samples, self.frames, self.events, self.scans, self.results = [], [], [], [], []
        self.delivered, self.review = {}, {}
        self.attempted = set()
        self.tracker = MangoTracker()
        self.state, self.selected = "SCENE_SCAN", None
        self.collisions = []
        self.initial_positions = None
        self.settled_support = {}

    def transition(self, state, message, phase=None, **values):
        self.state = state
        self.events.append(dict(time_s=float(self.data.time), state=state, phase=phase or state,
                                track_id=self.selected["track_id"] if self.selected else None,
                                reason=message, **values))
        print(f"{self.data.time:7.3f} {state:17s} {message}", flush=True)

    def record(self, trace=None, body=-1):
        time = float(self.data.time)
        if self.samples and time == self.samples[-1]["time_s"]:
            return
        trace = trace or {}
        target = self.selected or {}
        row = dict(time_s=time, phase=trace.get("phase", self.state), state=self.state,
                   selected_id=target.get("track_id"), selected_body_id=body,
                   route=target.get("decision", {}).get("bin"), long_mm=1000*target["long_axis_m"] if target else None,
                   short_mm=1000*target["short_axis_m"] if target else None,
                   appearance=target.get("appearance"), completed_count=len(self.delivered),
                   review_count=len(self.review), active_count=trace.get("tip_count", 0),
                   table_normal_n=trace.get("ball_table_normal_n", 0.0), warning=trace.get("warning", ""),
                   clearance_mm=trace.get("ball_clearance_mm"), slip_mm=trace.get("relative_slip_mm"))
        for digit, sensor in zip(DIGITS, self.sensors):
            row[f"touch_{digit}_n"] = float(self.data.sensordata[sensor])
            row[f"normal_{digit}_n"] = trace.get(f"ball_normal_{digit}_n", 0.0)
        for body, support in self.table_supports().items():
            row[f"body_{body}_table_normal_n"] = support
            self.support[body].append(support)
        self.samples.append(row)
        self.frames.append(self.data.qpos.copy())

    def check_contacts(self, selected=None):
        fruit_geoms = set(self.colliders.values())
        forbidden_hand_contact = (fruit_geoms - {self.colliders.get(selected)}) | self.bin_geoms | {self.table}
        wrench = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            a, b = map(int, contact.geom)
            if a in fruit_geoms and b in fruit_geoms:
                reason = "Fruit-to-fruit contact"
            elif any(self.arm[g] for g in (a, b)):
                reason = "Arm contact"
            elif ((self.hand[a] and b in forbidden_hand_contact)
                  or (self.hand[b] and a in forbidden_hand_contact)):
                reason = "Hand contact with workcell or other fruit"
            else:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            if wrench[0] > .04 or contact.dist < -.00005:
                event = dict(time_s=float(self.data.time), phase=self.state, reason=reason,
                             geoms=[self.model.geom(g).name or str(g) for g in (a, b)],
                             force_n=float(wrench[0]), gap_m=float(contact.dist))
                self.collisions.append(event)
                raise RuntimeError(f"{reason}: {event['geoms']} / {event['force_n']:.3f} N")

    def table_supports(self):
        forces = dict.fromkeys(self.colliders, 0.)
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            if self.table in contact.geom:
                other = int(contact.geom[1] if contact.geom[0] == self.table else contact.geom[0])
                if other in self.body_by_collider:
                    mujoco.mj_contactForce(self.model, self.data, index, wrench)
                    forces[self.body_by_collider[other]] += float(wrench[0])
        return forces

    def step_idle(self, seconds):
        for _ in range(round(seconds/self.dt)):
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            self.record()
            self.check_contacts()

    def scan(self):
        self.selected = None
        self.transition("SCENE_SCAN", "Acquire current infeed RGB-D with the arm in standby")
        folder = self.output / "scans" / f"scan_{len(self.scans)+1:02d}"
        rgb, depth, camera = capture(self.model, self.data, folder)
        measurements, _ = detect_mangoes(rgb, depth, camera, self.top, self.config["scan_rois_world_xy_m"])
        observed = self.tracker.update(measurements)
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for item in observed:
            decision = classify_target(item, self.config)
            x, y = item["center_world_m"][:2]
            left, right, bottom, top = self.config["grasp_reach_world_xy_m"]
            if decision["motion_authorized"] and not (left <= x <= right and bottom <= y <= top):
                decision = dict(bin="review", motion_authorized=False, reason="Outside configured grasp reach")
            item["decision"] = decision
            track = item["track_id"]
            if not decision["motion_authorized"]:
                self.review[track] = item
            x1, y1, x2, y2 = item["bbox_xyxy"]
            color = (60, 180, 255) if not decision["motion_authorized"] else (110, 235, 120)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            label = f"T{track:02d} {decision['bin']} {1000*item['long_axis_m']:.1f}x{1000*item['short_axis_m']:.1f} mm"
            point = (max(5, min(x1, image.shape[1]-300)), max(17, y1-7))
            cv2.putText(image, label, point, cv2.FONT_HERSHEY_SIMPLEX, .47, (10, 10, 10), 3, cv2.LINE_AA)
            cv2.putText(image, label, point, cv2.FONT_HERSHEY_SIMPLEX, .47, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(folder / "annotated.png"), image)
        scan = dict(time_s=float(self.data.time), folder=str(folder.relative_to(self.output)), detections=observed)
        self.scans.append(scan)
        write_json(folder / "decisions.json", scan)
        eligible = [item for item in observed if item["decision"]["motion_authorized"]
                    and item["track_id"] not in self.attempted and item["track_id"] not in self.delivered
                    and item["track_id"] not in self.review]
        return sorted(eligible, key=lambda item: (item["decision"]["bin"] == "reject", -item["quality"]))

    def bind(self, target):
        """Resolve contact ownership after image-only selection, with a fail-closed spatial gate."""
        center = target["center_world_m"]
        matches = sorted((float(np.linalg.norm(self.data.xpos[body]-center)), body)
                         for body in self.colliders if body not in self.delivered.values())
        error, body = matches[0]
        if error > self.config["max_binding_error_m"] or (
                len(matches) > 1 and matches[1][0]-error < self.config["minimum_binding_separation_m"]):
            raise RuntimeError("Ambiguous vision-to-contact association")
        return body, error

    def check_bin(self, body, route):
        center = bin_centers(self.config)[route]
        footprint = world_vertices(self.model, self.data, self.visuals[body])[:, :2]
        margin = np.array(self.config["bin_inner_xy_m"])/2 - np.max(np.abs(footprint-center), axis=0)
        measured = np.asarray(self.support[body])
        weight = self.settled_support.get(body, 0.)
        address = self.qpos_address[body]
        positions = np.array([qpos[address:address+3] for qpos in self.frames[-len(measured):]])
        drift = float(1000*np.max(np.linalg.norm(positions-positions[0], axis=1))) if len(measured) else None
        ratio = measured/weight if weight > .3 else np.array([])
        passed = bool(np.min(margin) >= 0 and len(ratio) == self.support[body].maxlen
                      and ratio.min() > .85 and .95 < ratio.mean() < 1.05 and drift <= .20)
        return dict(passed=passed, min_footprint_margin_mm=float(1000*np.min(margin)),
                    body_position_m=self.data.xpos[body].tolist(), support_n=float(measured[-1]) if len(measured) else None,
                    settled_support_n=weight, window_s=len(measured)*self.dt, body_drift_mm=drift,
                    minimum_support_ratio=float(ratio.min()) if len(ratio) else None,
                    mean_support_ratio=float(ratio.mean()) if len(ratio) else None)


    def create_grasp(self, body, target, folder):
        return LiveGrasp(self, body, target, folder)

    def run(self, observe_only=False):
        self.record()
        self.step_idle(self.config["initial_settle_s"])
        self.initial_positions = {body: self.data.xpos[body].copy() for body in self.colliders}
        self.settled_support = {body: float(np.median(list(forces)[-round(.25/self.dt):]))
                                for body, forces in self.support.items()}
        for _ in range(len(self.colliders)+1):
            candidates = self.scan()
            if observe_only or not candidates:
                break
            self.selected = target = candidates[0]
            track = target["track_id"]
            self.attempted.add(track)
            self.transition("TARGET_SELECT", target["decision"]["reason"])
            folder = self.output / f"track_{track:02d}"
            folder.mkdir()
            grasp, body, placement = None, None, None
            failure = ""
            try:
                body, error = self.bind(target)
                self.events[-1].update(body_id=int(body), association_error_mm=1000*error)
                grasp = self.create_grasp(body, target, folder)
                grasp.run()
                self.transition("VERIFY", "Verify footprint inside the selected bin, support and rest")
                placement = self.check_bin(body, target["decision"]["bin"])
                if not placement["passed"]:
                    raise RuntimeError("Physical resting footprint/support failed bin verification")
                self.delivered[track] = body
                self.tracker.mark_completed(track)
                grasp.return_home()
                self.selected = None
                self.step_idle(.25)
            except Exception as exc:
                failure = str(exc)
                raise
            finally:
                metrics = (grasp.save(failure) if grasp is not None else
                           dict(track_id=track, body_id=body, decision=target["decision"],
                                error=failure, failure_phase="TARGET_SELECT"))
                metrics["placement"] = placement
                self.results.append(metrics)
                write_json(folder / "metrics.json", metrics)
        self.transition("COMPLETE", "No additional authorized infeed targets")
        self.step_idle(self.config["final_dwell_s"])

    def finish(self, error, observe_only):
        timestamps = np.array([row["time_s"] for row in self.samples])
        np.savez_compressed(self.output/"physics.npz", times=timestamps, qpos=np.asarray(self.frames))
        save_rows(self.output/"telemetry.csv", self.samples)
        save_rows(self.output/"events.csv", self.events)
        write_json(self.output/"vision_decisions.json", self.scans)
        write_json(self.output/"collision_events.json", self.collisions)
        expected = []
        for body, truth in self.truth.items():
            trial = next((result for result in self.results if result["body_id"] == body), None)
            route = truth["expected_route"]
            item = dict(body_id=int(body), **truth)
            if self.initial_positions is not None:
                position = self.initial_positions[body]
                image_matches = sorted((float(np.linalg.norm(np.asarray(det["center_world_m"])-position)), det["track_id"], det)
                                       for det in (self.scans[0]["detections"] if self.scans else []))
                observed = image_matches[0][2] if image_matches and image_matches[0][0] < .035 else None
                item.update(initial_detection=observed, position_change_mm=float(
                    1000*np.linalg.norm(self.data.xpos[body]-position)))
            if route == "review":
                observed = item.get("initial_detection")
                item["passed"] = bool(observed and observed["track_id"] in self.review
                                      and observed["decision"]["bin"] == "review" and trial is None
                                      and item["position_change_mm"] < 2.)
            else:
                item["final_bin"] = self.check_bin(body, route)
                item["passed"] = bool(trial and not trial["error"] and trial["decision"]["bin"] == route
                                      and trial["hold"]["passed"] and trial["transport_passed"]
                                      and trial.get("placement", {}).get("passed") and item["final_bin"]["passed"])
            expected.append(item)
        continuous = bool(len(timestamps) > 1 and np.allclose(np.diff(timestamps), self.dt, atol=1e-9, rtol=0.))
        initial_detected = len(self.scans[0]["detections"]) if self.scans else 0
        completed = sum(item["passed"] for item in expected if item["expected_route"] != "review")
        review_count = sum(item["passed"] for item in expected if item["expected_route"] == "review")
        physical_expected = sum(item["expected_route"] != "review" for item in expected)
        repeat_free = len(self.results) == len({trial["track_id"] for trial in self.results})
        decision_ok = initial_detected == len(expected) and all(
            item.get("initial_detection", {}).get("decision", {}).get("bin") == item["expected_route"]
            for item in expected if item.get("initial_detection")) and all(
                item.get("initial_detection") is not None for item in expected)
        passed = (not observe_only and not error and continuous and not self.collisions and repeat_free
                  and decision_ok and completed == physical_expected and review_count == len(expected)-physical_expected)
        summary = dict(passed=passed, error=error, observe_only=observe_only, complete_physics_clock=continuous,
                       samples=len(timestamps), dt_s=self.dt, duration_s=float(self.data.time), model_nq=self.model.nq,
                       actuator_count=self.model.nu, tactile_sensor_count=len(self.sensors), initial_detected=initial_detected,
                       soft_force_n=self.config["soft_force_n"], abort_force_n=self.config["abort_force_n"],
                       eligible_physical_count=physical_expected, physical_completed=completed,
                       physical_success_rate=completed/physical_expected if physical_expected else None, manual_review_count=review_count,
                       initial_vision_decisions_passed=decision_ok, no_repeated_target=repeat_free,
                       abnormal_collisions=len(self.collisions), retries=0, instances=expected, trials=self.results)
        write_json(self.output/"summary.json", summary)
        save_rows(self.output/"instances.csv", [{**{key: item[key] for key in
                   ("body_id", "specimen", "appearance", "expected_route", "passed")},
                   "track_id": item.get("initial_detection", {}).get("track_id") if item.get("initial_detection") else None}
                  for item in expected])
        print(json.dumps({k: v for k, v in summary.items() if k not in ("instances", "trials")},
                         indent=2, ensure_ascii=False), flush=True)
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DAY6_CONFIG)
    parser.add_argument("--observe-only", action="store_true")
    args = parser.parse_args()
    config = {**json.loads(CONFIG.read_text()), **json.loads(args.config.read_text())}
    for name, y in config.get("bin_y_overrides_m", {}).items():
        config["bins"][name]["y_m"] = y
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"experiment_config.json", config)
    episode = Episode(args.output.resolve(), config)
    error = ""
    try:
        episode.run(args.observe_only)
    except Exception as exc:
        error = str(exc)
        episode.transition("SAFE_STOP", error)
        (args.output/"exception.txt").write_text(traceback.format_exc())
    passed = episode.finish(error, args.observe_only)
    return 0 if passed or args.observe_only and not error else 1


if __name__ == "__main__":
    raise SystemExit(main())
