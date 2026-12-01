"""Audit a recorded continuous sorting episode without advancing its physics."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np

DIGITS = ("thumb", "index", "middle", "ring", "pinky")
FORCES = tuple(f"{kind}_{digit}_n" for kind in ("touch", "normal") for digit in DIGITS)
PHASES = ("TARGET_SELECT", "OPEN_APPROACH", "PROBE", "WRAP", "LIFT", "HOLD",
          "TRANSPORT", "PLACE", "RELEASE", "RETREAT", "VERIFY", "RETURN_HOME")
FRAME_FIELDS = ("state", "phase", "selected_id", "route", "long_mm", "short_mm", "appearance",
                "completed_count", "review_count", "active_count", "table_normal_n", "warning", *FORCES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(folder, name):
    return json.loads((folder/name).read_text())


def load_csv(folder, name):
    with (folder/name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def values(rows, key):
    return np.array([float(row[key]) for row in rows])


def sample_index(times, event_time):
    index = int(np.searchsorted(times, event_time - 1e-9))
    require(index < len(times) and abs(times[index] - event_time) < 1e-8,
            f"Event timestamp {event_time:.9f} has no physics row")
    return index


def ordered_phase_events(events, track):
    matching = [event for event in events if event["track_id"] == str(track)]
    phases = [event["phase"] for event in matching]
    require(all(phases.count(phase) == 1 for phase in PHASES),
            f"Track {track} has repeated or missing required events")
    indices = [phases.index(phase) for phase in PHASES]
    ordered = [matching[index] for index in indices]
    stamps = values(ordered, "time_s")
    # Selection/approach and verify/home are immediate controller transitions.
    require(np.all(np.diff(indices) > 0) and np.all(np.diff(stamps) >= 0)
            and np.all(np.diff(stamps[1:-1]) > 0),
            f"Track {track} has out-of-order phases")
    return dict(zip(PHASES, stamps, strict=True))


def scene_bodies(model, count):
    bodies = {}
    for number in range(1, count+1):
        name = f"fruit_{number:02d}"
        body = model.body(name).id
        joint = model.body_jntadr[body]
        require(model.body_jntnum[body] == 1 and
                model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE and model.body_mass[body] > 0,
                f"{name} is not an independent massive free body")
        body_geoms = {
            "visual": model.geom(f"{name}_visual").id,
            "collision": model.geom(f"{name}_collision").id,
        }
        for geom in body_geoms.values():
            require(model.geom_bodyid[geom] == body and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH,
                    f"{name} is missing its visual or physical mesh")
        collision = body_geoms["collision"]
        require(model.geom_contype[collision] != 0 or model.geom_conaffinity[collision] != 0,
                f"{name} has disabled collision categories")
        bodies[body] = (model.jnt_qposadr[joint], body_geoms["visual"])
    require(len({address for address, _ in bodies.values()}) == count,
            "Fruit joint addresses are not independent")
    return bodies


def mesh_margin(model, scratch, qpos, visual, center, half):
    # Kinematics on an offline scratch object only. No mj_step and no forces
    # are regenerated from this pose-only archive.
    scratch.qpos[:] = qpos
    mujoco.mj_kinematics(model, scratch)
    mesh = model.geom_dataid[visual]
    start = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
    world = vertices @ scratch.geom_xmat[visual].reshape(3, 3).T + scratch.geom_xpos[visual]
    return float(np.min(half - np.max(np.abs(world[:, :2] - center), axis=0))), world


def audit_rest(record, body_pos, support, end, dt):
    window = round(.45/dt)
    require(end+1 >= window, "Rest verification precedes its physical evidence")
    positions = body_pos[end+1-window:end+1]
    weight = record["settled_support_n"]
    require(weight > .3, "Rest verification has invalid calibrated weight")
    ratio = support[end+1-window:end+1]/weight
    drift = 1000*float(np.linalg.norm(positions-positions[0], axis=1).max())
    require(record["passed"] and abs(record["window_s"]-window*dt) < 1e-8
            and record["support_n"] == support[end]
            and abs(record["minimum_support_ratio"]-ratio.min()) < 1e-8
            and abs(record["mean_support_ratio"]-ratio.mean()) < 1e-8
            and abs(record["body_drift_mm"]-drift) < 1e-6
            and ratio.min() > .85 and .95 < ratio.mean() < 1.05 and drift <= .20
            and np.allclose(body_pos[end], record["body_position_m"], rtol=0, atol=1e-7),
            "Archived support or 450 ms body drift violates the bin rest criteria")


def audit_video(folder, times, telemetry, require_video, ffprobe):
    manifest = folder/"continuous_sorting_frames.csv"
    media = folder/"continuous_sorting.mp4"
    if not manifest.is_file() and not media.is_file():
        require(not require_video, "Missing replay MP4 and frame manifest")
        return None
    require(manifest.is_file() and media.is_file(), "Replay MP4 and manifest must both exist")
    frames = load_csv(folder, manifest.name)
    require(bool(frames), "Empty replay manifest")
    stream_result = subprocess.run(
        [str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,r_frame_rate", "-of", "json", str(media)],
        check=True, text=True, capture_output=True)
    stream = json.loads(stream_result.stdout)["streams"][0]
    fps = float(Fraction(stream["r_frame_rate"]))
    require(fps > 0 and int(stream["nb_frames"]) == len(frames),
            "MP4 frame count or rate differs from manifest")
    samples = np.array([int(row["sample_index"]) for row in frames])
    require(np.array_equal([int(row["frame"]) for row in frames], np.arange(len(frames)))
            and samples[0] == 0 and samples[-1] == len(times)-1 and np.all(np.diff(samples) >= 0),
            "Video misses recorded endpoints or changes physics sample order")
    require(np.allclose(values(frames, "video_pts_s"), np.arange(len(frames))/fps, rtol=0, atol=1e-8),
            "Video timestamps do not follow encoder frame rate")
    expected = np.searchsorted(times, times[0] + values(frames[:-1], "video_pts_s") + 1e-9,
                               side="right") - 1
    require(np.array_equal(samples[:-1], expected),
            "Replay skips or retimes saved samples before its final endpoint frame")
    for row, sample in zip(frames, samples, strict=True):
        for key in ("sample_time_s", "overview_sample_time_s", "pip_sample_time_s"):
            require(abs(float(row[key])-times[sample]) < 1e-8, f"Video {key} differs from physics")
        require(all(row[key] == telemetry[sample][key] for key in FRAME_FIELDS),
                f"Video status or tactile overlay differs from telemetry at frame {row['frame']}")
    return dict(frames=len(frames), fps=fps, pixels=[stream["width"], stream["height"]])


def verify(folder, require_video, ffprobe, video_dir=None):
    summary = load_json(folder, "summary.json")
    require(summary["passed"] is True and not summary["error"] and not summary["observe_only"],
            f"Recorded episode did not pass: {summary['error'] or 'incomplete acceptance'}")
    config = load_json(folder, "experiment_config.json")
    telemetry = load_csv(folder, "telemetry.csv")
    events = load_csv(folder, "events.csv")
    scans = load_json(folder, "vision_decisions.json")
    collisions = load_json(folder, "collision_events.json")
    require(collisions == [] and summary["abnormal_collisions"] == 0
            and not any(row["state"] == "SAFE_STOP" for row in events),
            "Episode recorded a collision or a safety stop")
    with np.load(folder/"physics.npz", allow_pickle=False) as archive:
        times, qpos = archive["times"], archive["qpos"]
    model = mujoco.MjModel.from_xml_path(str(folder/"scene.xml"))
    dt = float(model.opt.timestep)
    n = len(times)
    require(times.shape == (n,) and n > 1 and qpos.shape == (n, model.nq)
            and np.isfinite(times).all() and np.isfinite(qpos).all(), "Invalid physics archive")
    require(abs(dt-.002) < 1e-12 and abs(times[0]) < 1e-12
            and np.allclose(np.diff(times), dt, rtol=0, atol=1e-9)
            and np.allclose(values(telemetry, "time_s"), times, rtol=0, atol=1e-9)
            and len(telemetry) == n == summary["samples"]
            and abs(summary["duration_s"]-times[-1]) < 1e-8 and summary["complete_physics_clock"],
            "Physics samples and telemetry do not share a continuous 2 ms clock")
    require(model.nu == summary["actuator_count"] == 29 and
            sum(model.sensor_type == mujoco.mjtSensor.mjSENS_TOUCH) == summary["tactile_sensor_count"] == 5,
            "Scene robot or touch sensor count differs")
    force = np.column_stack([values(telemetry, key) for key in FORCES])
    require(np.isfinite(force).all() and force.min() >= -1e-8
            and force[:, 5:].max() <= config["abort_force_n"] + 1e-8,
            "Invalid touch telemetry or the paired force exceeds the configured abort limit")
    require(bool(events) and np.all(np.diff(values(events, "time_s")) >= 0)
            and events[-1]["state"] == "COMPLETE", "Events end before a complete episode or are out of order")
    for stamp in values(events, "time_s"):
        sample_index(times, stamp)

    instances = summary["instances"]
    count = len(config["initial_scene"])
    bodies = scene_bodies(model, count)
    require(count == len(instances) == len(bodies) and set(bodies) == {i["body_id"] for i in instances}
            and model.nq == 29+7*count and model.neq == 0 and model.opt.gravity[2] < 0,
            "Wrong number of simulated fruits or a nonphysical scene constraint")
    require(bool(scans) and len(scans[0]["detections"]) == count == summary["initial_detected"],
            "Initial RGB-D targets are missing or duplicated")
    for scan in scans:
        sample_index(times, scan["time_s"])
        scan_folder = folder/scan["folder"]
        calibration = load_json(scan_folder, "calibration.json")
        depth = np.load(scan_folder/"depth_m.npy", allow_pickle=False)
        require(load_json(scan_folder, "decisions.json") == scan
                and depth.shape == (calibration["height"], calibration["width"])
                and np.isfinite(depth).all() and depth.min() > 0.
                and (scan_folder/"rgb.png").stat().st_size > 0
                and (scan_folder/"annotated.png").stat().st_size > 0,
                f"RGB-D evidence is incomplete for {scan['folder']}")
    detections = {row["track_id"]: row for row in scans[0]["detections"]}
    trials = summary["trials"]
    instance_rows = load_csv(folder, "instances.csv")
    require(len(instance_rows) == len(instances) and
            {int(row["body_id"]): row["track_id"] for row in instance_rows} ==
            {item["body_id"]: str(item["initial_detection"]["track_id"]) for item in instances} and
            all(row["passed"] == "True" for row in instance_rows),
            "Instance CSV disagrees with summary routes or track associations")
    selected = [e for e in events if e["state"] == "TARGET_SELECT"]
    selected_tracks = [int(event["track_id"]) for event in selected]
    selected_bodies = {int(event["body_id"]) for event in selected}
    n_review = sum(item["expected_route"] == "review" for item in config["initial_scene"])
    n_physical = count-n_review
    require(n_physical >= 2 and
            len(selected_tracks) == len(set(selected_tracks)) == len(selected_bodies) == len(trials) == n_physical
            and set(selected_tracks) == {trial["track_id"] for trial in trials}
            and summary["eligible_physical_count"] == summary["physical_completed"] == n_physical
            and summary["manual_review_count"] == n_review and summary["physical_success_rate"] == 1.
            and summary["initial_vision_decisions_passed"] and summary["no_repeated_target"]
            and summary["retries"] == 0,
            "Counts, unique selections, or fail-closed acceptance do not agree")
    require(len(detections) == count, "Initial detections reuse a track ID")
    require(int(telemetry[-1]["completed_count"]) == n_physical
            and int(telemetry[-1]["review_count"]) == n_review,
            "Final telemetry totals disagree with accepted outcomes")

    scratch = mujoco.MjData(model)
    records, windows, pending = [], {}, {}
    episode_rows = {float(row["time_s"]): row for row in telemetry}
    for body, instance, source in zip(bodies, instances, config["initial_scene"], strict=True):
        require(instance["body_id"] == body and instance["passed"] is True
                and all(instance[key] == source[key] for key in ("specimen", "appearance", "expected_route")),
                f"Instance metadata differs from actual scene slot {body}")
        track = instance["initial_detection"]["track_id"]
        require(detections.get(track) == instance["initial_detection"]
                and detections[track]["decision"]["bin"] == source["expected_route"],
                f"Track {track} initial image decision is not archived or is the wrong route")
        address, visual = bodies[body]
        body_pos = qpos[:, address:address+3]
        if source["expected_route"] == "review":
            require(track not in selected_tracks and body not in selected_bodies
                    and not detections[track]["decision"]["motion_authorized"],
                    f"Review target {track} authorized for physical sorting")
            i = sample_index(times, scans[0]["time_s"])
            displacement = 1000*float(np.linalg.norm(body_pos[i:] - body_pos[i], axis=1).max())
            require(displacement < 2., f"Review target {track} was disturbed by {displacement:.3f} mm")
            records.append(dict(track_id=track, route="review", maximum_displacement_mm=displacement))
            continue

        trial, = [t for t in trials if t["track_id"] == track and t["body_id"] == body]
        event, = [e for e in selected if int(e["track_id"]) == track and int(e["body_id"]) == body]
        track_folder = folder/f"track_{track:02d}"
        track_metrics = load_json(track_folder, "metrics.json")
        target = load_json(track_folder, "grasp_target.json")
        capture = next(scan for scan in reversed(scans) if scan["time_s"] <= float(event["time_s"])+1e-8)
        observation, = [d for d in capture["detections"] if d["track_id"] == track]
        require(track_metrics == trial and not trial["error"] and trial["placement"]["passed"]
                and trial["transport_passed"] and trial["hold"]["passed"]
                and trial["decision"] == observation["decision"] == target["route"]
                and target["center_world_m"] == observation["center_world_m"]
                and target["long_axis_world_xy"] == observation["long_axis_world_xy"]
                and target["axes_m"] == [.5*observation[key] for key in
                                          ("long_axis_m", "short_axis_m", "thickness_m")]
                and trial["decision"]["motion_authorized"], f"Track {track} failed its recorded acceptance")
        phases = ordered_phase_events(events, track)
        require(float(event["time_s"]) == phases["TARGET_SELECT"]
                and abs(phases["TRANSPORT"]-phases["HOLD"]-2.2) < 1e-8,
                f"Track {track} has a shortened or rescheduled HOLD")
        live = [row for row in telemetry if row["selected_id"] == str(track)]
        hold = [row for row in live if row["phase"] == "HOLD"]
        carry = [row for row in live if row["phase"] == "TRANSPORT"]
        return_rows = [row for row in live if row["phase"] == "RETURN_HOME"]
        return_steps = round(config["standby_return_s"]/dt)
        require(len(return_rows) == return_steps and
                abs(float(return_rows[-1]["time_s"])-phases["RETURN_HOME"]-return_steps*dt) < 1e-8,
                f"Track {track} did not record a complete standby return")
        trial_trajectory = load_csv(track_folder, "trajectory.csv")
        trial_force = load_csv(track_folder, "finger_forces.csv")
        require(np.array_equal(values(trial_trajectory, "time_s"), values(trial_force, "time_s")),
                f"Track {track} trajectory and finger CSV clocks differ")
        for row in trial_force[1:]:
            time = float(row["time_s"])
            episode_row = episode_rows.get(time)
            # The seeded pre-approach row is the only duplicate.
            require(episode_row and row["state"] == episode_row["phase"]
                    and all(row[key] == episode_row[key] for key in FORCES),
                    f"Track {track} detailed force does not match its episode sample at {time:.3f}s")
        require(len(hold) == trial["hold"]["samples"] == round(2.2/dt) and len(carry) > 0
                and all(row["selected_body_id"] == str(body) for row in hold+carry)
                and np.all(values(hold, "active_count") == 5)
                and values(hold, "slip_mm").max() <= 11.
                and values(hold+carry, "clearance_mm").min() > 40.
                and values(hold+carry, "table_normal_n").max() < .02,
                f"Track {track} HOLD or transport is missing physical evidence")
        verified_index = sample_index(times, phases["VERIFY"])
        half = np.asarray(config["bin_inner_xy_m"])/2.
        center = np.array([config["bin_outer_x_m"] + half[0], config["bins"][source["expected_route"]]["y_m"]])
        final_margin, _ = mesh_margin(model, scratch, qpos[-1], visual, center, half)
        initial_margin, vertices = mesh_margin(model, scratch, qpos[verified_index], visual, center, half)
        # Bound displacement of every visible mesh vertex for every recorded
        # pose after VERIFY. This independently certifies staying inside the bin.
        rotation = qpos[verified_index:, address+3:address+7]
        require(np.allclose(np.linalg.norm(rotation, axis=1), 1., rtol=0, atol=1e-6),
                f"Track {track} has invalid archived free-joint orientations")
        chord = np.minimum(np.linalg.norm(rotation - rotation[0], axis=1),
                           np.linalg.norm(rotation + rotation[0], axis=1))
        radius = float(np.linalg.norm(vertices-body_pos[verified_index], axis=1).max())
        motion = np.linalg.norm(body_pos[verified_index:] - body_pos[verified_index], axis=1)
        worst_margin = initial_margin - float(np.max(motion + 2*radius*chord))
        support = instance["final_bin"]
        sample_support = values(telemetry, f"body_{body}_table_normal_n")
        settle_index = sample_index(times, scans[0]["time_s"])
        settle_window = round(.25/dt)
        require(settle_index+1 >= settle_window and np.isfinite(sample_support).all(),
                f"Track {track} lacks its 250 ms initial support baseline")
        measured_weight = np.median(sample_support[settle_index+1-settle_window:settle_index+1])
        require(abs(measured_weight-support["settled_support_n"]) < 1e-8
                and abs(measured_weight-trial["placement"]["settled_support_n"]) < 1e-8
                and abs(measured_weight-target["support_weight_N"]) < 1e-8,
                f"Track {track} altered its measured initial support baseline")
        audit_rest(trial["placement"], body_pos, sample_support, verified_index, dt)
        audit_rest(support, body_pos, sample_support, n-1, dt)
        require(abs(1000*final_margin-support["min_footprint_margin_mm"]) < 1e-4
                and abs(1000*initial_margin-trial["placement"]["min_footprint_margin_mm"]) < 1e-4
                and worst_margin >= -1e-8,
                f"Track {track} lacks verified persistent bin footprint")
        windows[track] = (phases["TARGET_SELECT"], phases["RETURN_HOME"])
        pending[track] = body
        records.append(dict(track_id=track, route=source["expected_route"], phases_s=phases,
                            final_footprint_margin_mm=1000*final_margin,
                            persistent_margin_lower_bound_mm=1000*worst_margin, final_support_n=support["support_n"]))

    require(len({i["track_id"] for i in records}) == count, "One detection was matched to multiple bodies")
    first = selected_tracks[0]
    others_during_first = {}
    for before, after in zip(selected_tracks, selected_tracks[1:]):
        stop = windows[before][1]+round(config["standby_return_s"]/dt)*dt
        require(stop <= windows[after][0]+1e-8, "Selected target work windows overlap")
        require(any(float(event["time_s"]) > stop and float(event["time_s"]) <= windows[after][0]+1e-8
                    for event in events if event["state"] == "SCENE_SCAN"),
                "No fresh RGB-D scan after the previous target returned home")
    start = sample_index(times, windows[first][0])
    end = sample_index(times, windows[first][1]+round(config["standby_return_s"]/dt)*dt)
    for body, (address, _) in bodies.items():
        if body == pending[first]:
            continue
        trajectory = qpos[start:end+1, address:address+3]
        drift = 1000*float(np.linalg.norm(trajectory-trajectory[0], axis=1).max())
        require(drift < 2., f"Non-selected body {body} moved {drift:.3f} mm during the first cycle")
        others_during_first[str(body)] = drift
    video = audit_video(folder if video_dir is None else video_dir, times, telemetry, require_video, ffprobe)
    return dict(passed=True, samples=n, timestep_s=dt, elapsed_sim_s=float(times[-1]),
                physical_targets=n_physical, manual_review=n_review, selected_track_order=selected_tracks,
                other_body_drift_during_first_mm=others_during_first, outcomes=records, video=video)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, help="read the replay from this directory")
    parser.add_argument("--require-video", action="store_true")
    parser.add_argument("--ffprobe", default="ffprobe", help="FFprobe executable (defaults to PATH)")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.trial, args.require_video, args.ffprobe, args.video_dir)
    except (ValueError, KeyError, TypeError, OSError, IndexError, RuntimeError, StopIteration,
            subprocess.SubprocessError) as exc:
        result = dict(passed=False, error=str(exc))
    output = json.dumps(result, indent=2, ensure_ascii=False)+"\n"
    print(output, end="")
    if args.report:
        args.report.write_text(output)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
