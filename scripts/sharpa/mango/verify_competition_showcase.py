"""Verify showcase contact geometry, frame evidence, and both encoded clocks."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image

from competition_showcase import (
    DAY9, DIGITS, EDIT, FPS, FRAME_FIELDS, KEYS, OUTPUT, RUN, Evidence, load, read_rows, write_json,
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset_fingerprints(xml):
    files = {}
    for node in ET.parse(xml).iter():
        for key, value in node.attrib.items():
            if key.startswith("file"):
                path = (xml.parent / value).resolve(strict=True)
                if path not in files:
                    files[path] = digest(path)
    return files


def scene_audit(replay, scene):
    base = replay.base
    alt = mujoco.MjModel.from_xml_path(str(scene))
    old_ids = [i for i in range(alt.ngeom) if not alt.geom(i).name.startswith("showcase_")]
    decorations = sorted(set(range(alt.ngeom)) - set(old_ids))
    assert len(old_ids) == base.ngeom and decorations
    assert all(base.geom(i).name == alt.geom(j).name for i, j in enumerate(old_ids))
    assert np.all(alt.geom_contype[decorations] == 0) and np.all(alt.geom_conaffinity[decorations] == 0)
    assert np.all(alt.geom_bodyid[decorations] == 0)
    assert (base.nq, base.nv, base.nu, base.njnt, base.nbody) == (alt.nq, alt.nv, alt.nu, alt.njnt, alt.nbody)
    for field in ("qpos0", "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_bodyid", "jnt_pos", "jnt_axis",
                  "body_pos", "body_quat", "body_mass", "body_inertia", "body_ipos", "body_iquat",
                  "mesh_vert", "mesh_face", "mesh_scale", "mesh_pos", "mesh_quat",
                  "cam_pos", "cam_quat", "cam_fovy", "actuator_gear", "actuator_ctrlrange"):
        assert np.array_equal(getattr(base, field), getattr(alt, field)), field
    for field in ("type", "contype", "conaffinity", "condim", "bodyid", "dataid", "size", "pos", "quat",
                  "friction", "solref", "solimp", "margin", "gap", "priority", "rbound"):
        name = f"geom_{field}"
        assert np.array_equal(getattr(base, name), getattr(alt, name)[old_ids]), field
    remap = np.full(alt.ngeom, -1)
    remap[old_ids] = np.arange(base.ngeom)
    for index in (1, 2):
        name = f"pair_geom{index}"
        assert np.array_equal(getattr(base, name), remap[getattr(alt, name)])
    orig_assets = asset_fingerprints(replay.folder / "scene.xml")
    assert orig_assets == asset_fingerprints(scene)
    original, display = mujoco.MjData(base), mujoco.MjData(alt)
    contacts = 0
    for sample, qpos in enumerate(replay.positions):
        for model, state in ((base, original), (alt, display)):
            state.qpos[:] = qpos
            mujoco.mj_kinematics(model, state)
            mujoco.mj_comPos(model, state)
            mujoco.mj_collision(model, state)
        assert np.array_equal(original.xpos, display.xpos), sample
        assert np.array_equal(original.xmat, display.xmat), sample
        assert original.ncon == display.ncon, sample
        if original.ncon:
            assert np.array_equal(original.contact.geom, remap[display.contact.geom]), sample
            for field in ("dist", "pos", "frame"):
                assert np.array_equal(getattr(original.contact, field), getattr(display.contact, field)), (sample, field)
        contacts += original.ncon
    return dict(physics_samples=len(replay.positions), collision_contacts=contacts,
                maximum_contact_position_gap_and_frame_difference=0, decoration_geoms=len(decorations),
                original_file_assets=len(orig_assets), original_kinematics_exact=True,
                mode="kinematics and collision replay; archived forces, no controller or step")


def media_audit(path, ffprobe, ffmpeg, expected):
    probe = subprocess.run(
        [str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_streams",
         "-show_entries", "stream=codec_name,width,height,pix_fmt,r_frame_rate,duration:frame=best_effort_timestamp_time",
         "-of", "json", str(path)], check=True, capture_output=True, text=True)
    import json
    stats = json.loads(probe.stdout)
    stream = stats["streams"][0]
    timestamps = np.array([float(frame["best_effort_timestamp_time"]) for frame in stats["frames"]])
    assert len(timestamps) == expected
    error = float(np.max(np.abs(timestamps - np.arange(len(timestamps)) / FPS)))
    assert error < 1e-6
    assert (stream["width"], stream["height"], stream["r_frame_rate"]) == (1920, 1080, "30/1")
    assert abs(float(stream["duration"]) - expected / FPS) < 1e-6
    # Decode independently, retaining the viewport, clock, and status at a manageable resolution.
    decoded = subprocess.run(
        [str(ffmpeg), "-nostdin", "-v", "error", "-xerror", "-threads", "4", "-i", str(path),
         "-vf", "scale=256:144", "-an", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        check=True, capture_output=True)
    frames = np.frombuffer(decoded.stdout, dtype=np.uint8).reshape((-1, 144, 256))
    assert len(frames) == expected
    return dict(**stream, frames=expected, max_pts_error_s=error,
                full_decode=True, sha256=digest(path)), frames


def verify_picture_mapping(technical, highlight, edit):
    technical_hashes = {hashlib.sha256(frame).digest() for frame in technical}
    assert len(technical_hashes) == len(technical)
    hashes = set()
    differences = []
    for row, picture in zip(edit, highlight):
        if not row["technical_frame"]:
            continue
        hashes.add(hashlib.sha256(picture).digest())
        source = technical[int(row["technical_frame"])]
        # The replay-speed badge is in the header. Compare the rendered MuJoCo viewport.
        view = np.s_[13:128, :189]
        differences.append(float(np.abs(picture[view].astype(np.int16) - source[view]).mean()))
    assert len(hashes) == len(differences)
    assert max(differences) < 2.0
    return dict(motion_frames_compared=len(differences), duplicate_motion_frames=0,
                mean_viewport_luma_difference_255=float(np.mean(differences)),
                max_frame_mean_viewport_luma_difference_255=max(differences))


def frame_audit(replay, output):
    technical = read_rows(output / "technical_validation.frames.csv")
    montage = read_rows(output / "competition_highlight.frames.csv")
    indices = np.array([int(row["sample_index"]) for row in technical])
    pts = np.array([float(row["video_pts_s"]) for row in technical])
    timeline = np.array([float(row["sample_time_s"]) for row in technical])
    assert np.array_equal(pts, np.arange(len(pts)) / FPS)
    assert np.array_equal(timeline, replay.times[indices])
    assert indices[0] == 0 and indices[-1] == len(replay.times) - 1 and np.all(np.diff(indices) > 0)
    assert np.all(timeline[:-1] <= pts[:-1] + 1e-9)
    assert np.all(replay.times[indices[:-1] + 1] > pts[:-1] - 1e-9)
    assert pts[-1] - timeline[-1] < 1 / FPS
    for i, row in enumerate(technical):
        raw = replay.telemetry[indices[i]]
        assert all(raw[key] == row[key] for key in FRAME_FIELDS[6:]), i
        digits = " ".join(DIGITS[k] for k in sorted(replay.contacts.get(indices[i], {})))
        assert row["contact_digits"] == (digits if row["shot"] != "overview" else ""), i
    transitions = []
    for event in replay.events:
        at = float(event["time_s"])
        frame = int(np.searchsorted(timeline, at - 1e-9, side="left"))
        assert frame < len(timeline) and 0 <= timeline[frame] - at + 1e-9 <= 1 / FPS + .002
        transitions.append(dict(**event, first_frame_at_or_after=frame, video_pts_s=pts[frame]))
    write_json(output / "technical_events.json", transitions)
    sampled = [int(row["technical_frame"]) for row in montage if row["technical_frame"]]
    assert all(right > left for left, right in zip(sampled, sampled[1:]))
    assert np.array_equal(np.array([float(row["video_pts_s"]) for row in montage]), np.arange(len(montage)) / FPS)
    expected_montage = []
    for section in EDIT:
        expected_montage += list(section.source_frames()) if section.first_frame is not None else [None] * (FPS * section.seconds)
    assert len(expected_montage) == len(montage) == 90 * FPS
    for row, expected in zip(montage, expected_montage):
        if expected is None:
            assert row["slide"] and not row["technical_frame"] and not row["sample_time_s"]
            continue
        assert int(row["technical_frame"]) == expected
        source = technical[expected]
        assert row["sample_time_s"] == source["sample_time_s"] and row["sample_index"] == source["sample_index"]
    return dict(technical_frames=len(technical), highlight_frames=len(montage), highlight_motion_frames=len(sampled),
                latest_prior_sample_worst_gap_s=float(np.max(pts[:-1] - timeline[:-1])),
                terminal_sim_time_s=timeline[-1], terminal_pts_s=pts[-1], terminal_padding_s=pts[-1] - timeline[-1],
                shot_frame_counts=dict(Counter(row["shot"] for row in technical)),
                contact_overlay_frames=sum(bool(row["contact_digits"]) for row in technical),
                archived_events=len(transitions), event_order_unchanged=True,
                frame_values_match_archived_telemetry=True), montage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--ffmpeg", type=Path, default=Path("/home/lyc/anaconda3/envs/dff/bin/ffmpeg"))
    parser.add_argument("--ffprobe", type=Path, default=Path("/home/lyc/anaconda3/envs/dff/bin/ffprobe"))
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    replay = Evidence(run)
    scene_state = scene_audit(replay, output / "industrial_scene.xml")
    print("Scene collision audit complete", flush=True)
    clock, edit = frame_audit(replay, output)
    full, tech_frames = media_audit(output / "technical_validation.mp4", args.ffprobe, args.ffmpeg,
                                    clock["technical_frames"])
    highlight, short_frames = media_audit(output / "competition_highlight.mp4", args.ffprobe, args.ffmpeg,
                                          clock["highlight_frames"])
    mapping = verify_picture_mapping(tech_frames, short_frames, edit)
    for name in (*KEYS, "ab_comparison.png", "rgbd_detection.png", "opening.png", "closing.png"):
        with Image.open(output / name) as image:
            assert image.size == (1920, 1080)
            image.load()
    original = DAY9 / "nominal_demo.mp4"
    day9_manifest = load(DAY9 / "nominal_demo.timeline.json")
    assert digest(run / "continuous_sorting.mp4") == day9_manifest["input_movie_sha256"]
    assert digest(run / "continuous_sorting_frames.csv") == day9_manifest["source_frames_sha256"]
    sources = [original, DAY9 / "nominal_independent_physics.json", DAY9 / "nominal_demo.timeline.json",
               *(run / name for name in ("physics.npz", "telemetry.csv", "events.csv", "experiment_config.json",
                                         "vision_decisions.json", "summary.json", "scene.xml", "manifest.json",
                                         "track_01/contact_pairs.csv", "track_03/contact_pairs.csv"))]
    write_json(output / "verification.json", dict(passed=True, source_run=run.name, scene=scene_state, clocks=clock,
               video=dict(technical=full, highlight=highlight, **mapping),
               sources_sha256={str(path.relative_to(DAY9.parent.parent.parent)): digest(path) for path in sources}))
    print("Both videos decoded and verified", flush=True)


if __name__ == "__main__":
    main()
