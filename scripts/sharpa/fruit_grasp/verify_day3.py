"""Independent physical and video checks for Day 3 HOLD evidence."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from day3_hold import HOLD_SECONDS, evaluate_hold
from grasp_roll_v2 import DIGITS, FPS, mujoco, read_rows
from workbench_presentation_video import HEIGHT, VIDEO, WIDTH

STAGES = ("OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRESHAPE_AND_CLOSE",
          "PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE", "LIFT", "HOLD",
          "TRANSPORT", "PLACE", "RELEASE", "RETREAT")


def verify_run(folder, reference):
    model = mujoco.MjModel.from_xml_path(str(folder/"grasp.xml"))
    np.testing.assert_array_equal(model.opt.gravity, reference.opt.gravity)
    for attr in ("size", "friction", "solref", "solimp"):
        np.testing.assert_array_equal(getattr(model.geom("fruit_collision"), attr),
                                      getattr(reference.geom("fruit_collision"), attr))
    assert model.body("test_fruit").mass[0] == reference.body("test_fruit").mass[0] == .15
    assert model.nu == 29 and model.nsensor == 5 and model.neq == 0
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    force = read_rows(folder/"grasp_contact_force.csv")
    events = read_rows(folder/"grasp_events.csv")
    metric = json.loads((folder/"metrics.json").read_text())
    assert metric["run_id"] == folder.name
    assert len(trajectory) == len(force) == metric["samples"]
    assert all(a["time_s"] == b["time_s"] and a["phase"] == b["state"]
               for a, b in zip(trajectory, force, strict=True))
    assert tuple(e["state"] for e in events if e["event"] == "enter") == STAGES
    assert events[-1]["event"] == "complete"
    assert not any(e["event"] in ("warning", "failure") for e in events)
    hold = [{**a, **{f"normal_{d}_n": b[f"normal_{d}_n"] for d in DIGITS}}
            for a, b in zip(trajectory, force, strict=True) if a["phase"] == "HOLD"]
    result = evaluate_hold(hold, HOLD_SECONDS, .011, 3., .02)
    assert result["passed"] and metric["hold"]["passed"] and metric["passed"]
    assert result["samples"] == 1100
    assert np.isclose(result["max_slip_mm"], metric["hold"]["max_slip_mm"])
    assert max(float(r["relative_slip_mm"]) for r in hold) > 0.
    for r in hold:
        assert int(r["tip_count"]) == 5
        assert all(float(r[f"normal_{d}_n"]) > .02 for d in DIGITS)
        assert all(float(r[k]) == 0 for k in
                   ("hand_self_normal_n", "ball_nonpad_normal_n", "hand_table_normal_n"))
    return dict(run_id=folder.name, samples=len(trajectory), hold=result)


def verify_video(folder, ffprobe="ffprobe"):
    frames = read_rows(folder/"video_frames.csv")
    force = read_rows(folder/"grasp_contact_force.csv")
    source = {row["time_s"]: row for row in force}
    assert any(row["state"] == "HOLD" for row in frames)
    for row in frames:
        measured = source[row["sample_time_s"]]
        assert row["state"] == measured["state"]
        assert row["overview_sample_time_s"] == row["pip_sample_time_s"] == row["sample_time_s"]
        for digit in DIGITS:
            for signal in ("touch", "normal", "filtered"):
                key = f"{signal}_{digit}_n"
                assert row[key] == measured[key]
    probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height,r_frame_rate,nb_frames", "-of", "json",
                            str(folder/VIDEO)], check=True, capture_output=True, text=True)
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"], stream["r_frame_rate"], int(stream["nb_frames"])) == (
        WIDTH, HEIGHT, f"{FPS}/1", len(frames))
    return dict(frames=len(frames), duration_s=len(frames)/FPS, width=WIDTH, height=HEIGHT,
                hold_frames=sum(row["state"] == "HOLD" for row in frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--ffprobe", default="ffprobe", help="FFprobe executable (defaults to PATH)")
    args = parser.parse_args()
    root = args.root
    reference = mujoco.MjModel.from_xml_path(str(root/"baseline_revalidation"/"grasp.xml"))
    report = dict(single=verify_run(root/"hold_single_final_20261120", reference), runs=[])
    for i in range(1, 6):
        report["runs"].append(verify_run(root/f"hold_repeat_{i:02d}_20261120", reference))
    report["video"] = verify_video(root/"hold_single_final_20261120", args.ffprobe)
    report["status"] = "passed"
    (root/"day3_verification.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"status": report["status"], "runs": len(report["runs"]),
                      "video": report["video"]}, indent=2))


if __name__ == "__main__":
    main()
