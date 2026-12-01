"""Audit the independent refinement, including enhanced video annotations."""

import argparse
import json

import numpy as np

from grasp_humanlike_refined import BASELINE, ROOT
from grasp_roll_v2 import DIGITS, columns, read_rows
from refined_analysis import analyze
from verify_humanlike import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffprobe", default="ffprobe", help="FFprobe executable (defaults to PATH)")
    args = parser.parse_args()
    video_check = verify(ROOT, BASELINE, args.ffprobe)
    baseline, refined = analyze(BASELINE), analyze(ROOT)
    if not refined["complete"]:
        raise AssertionError("Refined grasp did not complete")
    if refined["stages"]["LIFT"]["max_table_normal_n"] > baseline["stages"]["LIFT"]["max_table_normal_n"]+.1:
        raise AssertionError("Lift retained excessive table contact")
    if refined["place_impact"]["table_normal_n"] >= baseline["place_impact"]["table_normal_n"]:
        raise AssertionError("Place impact did not improve")
    if refined["stages"]["RELEASE"]["min_table_normal_n"] < 1.25:
        raise AssertionError("Table did not continuously support release")
    if refined["stages"]["RELEASE"]["max_ball_drop_from_start_mm"] > .5:
        raise AssertionError("Ball dropped during release")
    rows = read_rows(ROOT/"grasp_contact_force.csv")
    frames = read_rows(ROOT/"grasp_video_frames.csv")
    diagnostics = read_rows(ROOT/"refined_diagnostics.csv")
    if len(diagnostics) != len(rows):
        raise AssertionError("Measured-joint diagnostic sample count mismatch")
    for i in range(3):
        if diagnostics[i]["arm_max_actual_jerk_rad_s3"] or diagnostics[i]["hand_max_actual_jerk_rad_s3"]:
            raise AssertionError("Jerk is undefined before the fourth qpos sample")
    for label in ("arm", "hand"):
        recorded = max(float(row[f"{label}_max_actual_jerk_rad_s3"])
                       for row in diagnostics if row[f"{label}_max_actual_jerk_rad_s3"])
        expected = refined["actual_joint_kinematics"][f"max_{label}_jerk_rad_s3"]
        if abs(recorded-expected) > 1e-6:
            raise AssertionError(f"Measured {label} jerk diagnostic mismatch")
    time = columns(rows, ["time_s"])[:, 0]
    raw = columns(rows, [f"touch_{digit}_n" for digit in DIGITS])
    rate = np.vstack((np.zeros((1, 5)), np.diff(raw, axis=0)/.002))
    peak = np.maximum.accumulate(raw, axis=0)
    lookup = {float(t): i for i, t in enumerate(time)}
    for frame in frames:
        index = lookup[float(frame["sample_time_s"])]
        for finger, digit in enumerate(DIGITS):
            if (abs(float(frame[f"force_rate_{digit}_n_s"])-rate[index, finger]) > 1e-8
                    or abs(float(frame[f"peak_{digit}_n"])-peak[index, finger]) > 1e-8):
                raise AssertionError(f"Enhanced annotation differs from CSV at frame {frame['frame']}")
    summary = dict(status="passed", video=video_check,
                   before_grasp_xy_mm=baseline["max_pre_lift_xy_mm"],
                   after_grasp_xy_mm=refined["max_pre_lift_xy_mm"],
                   two_mm_attempt_met=refined["max_pre_lift_xy_mm"] < 2,
                   before_place_table_peak_n=baseline["place_impact"]["table_normal_n"],
                   after_place_table_peak_n=refined["place_impact"]["table_normal_n"],
                   release_min_table_n=refined["stages"]["RELEASE"]["min_table_normal_n"],
                   release_max_ball_drop_mm=refined["stages"]["RELEASE"]["max_ball_drop_from_start_mm"],
                   annotation_frames_checked=len(frames))
    (ROOT/"refined_verification.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
