"""Audit model invariants, paired force logging, and video/CSV synchronization."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from grasp_roll_v2 import DIGITS, FPS, HEIGHT, OUT, WIDTH, columns, mujoco, read_rows


def verify(folder, baseline, ffprobe):
    old = mujoco.MjModel.from_xml_path(str(baseline/"grasp.xml"))
    model = mujoco.MjModel.from_xml_path(str(folder/"grasp.xml"))
    for label, actual, expected in (
        ("actuators", model.nu, 29), ("sensors", model.nsensor, 5),
        ("constraints", model.neq, 0), ("mass_kg", model.body_mass[model.body("test_fruit").id], .15),
        ("radius_m", model.geom_size[model.geom("fruit_collision").id, 0], .035),
    ):
        if actual != expected:
            raise AssertionError(f"{label}: {actual} != {expected}")
    for name, actual, expected in (
        ("gravity", model.opt.gravity, old.opt.gravity),
        ("fruit_friction", model.geom_friction[model.geom("fruit_collision").id],
         old.geom_friction[old.geom("fruit_collision").id]),
        ("fruit_solref", model.geom_solref[model.geom("fruit_collision").id],
         old.geom_solref[old.geom("fruit_collision").id]),
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=name)
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    readings = read_rows(folder/"grasp_contact_force.csv")
    frames = read_rows(folder/"grasp_video_frames.csv")
    events = read_rows(folder/"grasp_events.csv")
    if events[-1]["event"] != "complete":
        raise AssertionError("Experiment did not complete")
    times = columns(trajectory, ["time_s"])[:, 0]
    force_times = columns(readings, ["time_s"])[:, 0]
    np.testing.assert_array_equal(times, force_times)
    np.testing.assert_allclose(np.diff(times), .002, rtol=0, atol=1e-10)
    normal = columns(readings, [f"normal_{digit}_n" for digit in DIGITS])
    touch = columns(readings, [f"touch_{digit}_n" for digit in DIGITS])
    touch_error = float(np.max(np.abs(normal-touch)))
    if touch_error > 1e-9:
        raise AssertionError(f"Touch/pad pair mismatch: {touch_error} N")
    vector = columns(readings, [f"pad_net_force_{axis}_n" for axis in "xyz"])
    summed = sum(columns(readings, [f"pad_force_{digit}_{axis}_n" for axis in "xyz"])
                 for digit in DIGITS)
    vector_error = float(np.max(np.abs(vector-summed)))
    if vector_error > 1e-9:
        raise AssertionError(f"Per-finger/net vector mismatch: {vector_error} N")
    pts = columns(frames, ["video_pts_s"])[:, 0]
    sample_times = columns(frames, ["sample_time_s"])[:, 0]
    np.testing.assert_allclose(np.diff(pts), 1/FPS, rtol=0, atol=1e-10)
    delta = pts-sample_times
    if np.min(delta) < -1e-10 or np.max(delta) > model.opt.timestep+1e-10:
        raise AssertionError("Video and telemetry timestamps disagree")
    time_to_index = {float(t): i for i, t in enumerate(times)}
    for frame in frames:
        index = time_to_index[float(frame["sample_time_s"])]
        for digit in DIGITS:
            for signal in ("touch", "normal", "filtered"):
                key = f"{signal}_{digit}_n"
                if abs(float(frame[key])-float(readings[index][key])) > 1e-12:
                    raise AssertionError(f"Video/CSV {key} mismatch at frame {frame['frame']}")
    video = folder/"grasp_humanlike_five_finger.mp4"
    probe = subprocess.run([str(ffprobe), "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
                            "-of", "json", str(video)], check=True, capture_output=True, text=True)
    stream = json.loads(probe.stdout)["streams"][0]
    if ((int(stream["width"]), int(stream["height"])) != (WIDTH, HEIGHT)
            or stream["r_frame_rate"] != "30/1" or int(stream["nb_frames"]) != len(frames)):
        raise AssertionError("Encoded MP4 stream differs from frame manifest")
    result = dict(status="passed", samples=len(times), video_frames=len(frames),
                  video_duration_s=len(frames)/FPS, max_video_sample_delay_ms=float(1000*np.max(delta)),
                  max_touch_pair_error_n=touch_error, max_pad_vector_sum_error_n=vector_error,
                  model_mass_kg=.15, model_radius_m=.035, gravity_m_s2=model.opt.gravity.tolist(),
                  friction=model.geom_friction[model.geom("fruit_collision").id].tolist(),
                  all_stages=[event["state"] for event in events if event["event"] == "enter"])
    (folder/"verification.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"humanlike_optimization")
    parser.add_argument("--baseline", type=Path, default=OUT)
    parser.add_argument("--ffprobe", type=Path, default=Path("/home/lyc/anaconda3/envs/dff/bin/ffprobe"))
    args = parser.parse_args()
    print(json.dumps(verify(args.output, args.baseline, args.ffprobe), indent=2))


if __name__ == "__main__":
    main()
