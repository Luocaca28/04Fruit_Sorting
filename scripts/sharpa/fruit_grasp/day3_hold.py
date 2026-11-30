"""Day 3 stationary hold using the existing Panda–Sharpa grasp controller."""

import argparse
import json
from pathlib import Path

import numpy as np

from grasp_approach_scene import FFMPEG, LIFT
from grasp_humanlike import metrics
from grasp_roll_v2 import ACTIVE_N, DIGITS, HERE, OUT, read_rows, write_rows
from workbench_presentation import TABLE_CENTER, TABLE_SIZE, THICKNESS, WorkbenchScene

ROOT = OUT / "day3_hold_validation"
HOLD_SECONDS = 2.2
MIN_HOLD_CLEARANCE_MM = 40.0
MAX_WRIST_DRIFT_MM = 3.0
MAX_WRIST_ROTATION_RAD = .02


def evaluate_hold(rows, duration_s, slip_abort_m, force_abort_n, max_table_n):
    """Evaluate recorded physical samples; retain measured values on failure."""
    hold = [r for r in rows if r["phase"] == "HOLD"]
    if not hold:
        return dict(passed=False, failure_reasons=["No HOLD physics samples"], samples=0,
                    duration_s=0., min_clearance_mm=None, max_slip_mm=None,
                    max_table_support_n=None, max_wrist_drift_mm=None,
                    peak_finger_normal_n={d: None for d in DIGITS},
                    abnormal_collision_peak_n=None)
    def maximum(key):
        return max(float(r[key]) for r in hold)
    def minimum(key):
        return min(float(r[key]) for r in hold)
    samples = len(hold)
    dt = float(hold[1]["time_s"])-float(hold[0]["time_s"]) if samples > 1 else 0.
    duration = samples*dt
    peaks = {digit: maximum(f"normal_{digit}_n") for digit in DIGITS}
    wrist = np.array([[float(r[f"wrist_m_{axis}"]) for axis in "xyz"] for r in hold]) if all(
        f"wrist_m_{axis}" in hold[0] for axis in "xyz") else None
    max_wrist_drift = (float(1000*np.max(np.linalg.norm(wrist-wrist[0], axis=1)))
                       if wrist is not None else None)
    collision = max(maximum(key) for key in (
        "hand_self_normal_n", "ball_nonpad_normal_n", "hand_table_normal_n"))
    reasons = []
    if abs(duration-duration_s) > max(dt/2, 1e-9):
        reasons.append(f"HOLD duration {duration:.3f} s, required {duration_s:.3f} s")
    if minimum("ball_clearance_mm") <= MIN_HOLD_CLEARANCE_MM:
        reasons.append("Fruit clearance below HOLD minimum")
    if maximum("relative_slip_mm") > 1000*slip_abort_m:
        reasons.append("Relative slip exceeded existing abort threshold")
    if maximum("ball_table_normal_n") >= max_table_n:
        reasons.append("Table resumed supporting fruit during HOLD")
    if min(int(r["tip_count"]) for r in hold) != 5 or min(
            minimum(f"normal_{d}_n") for d in DIGITS) <= ACTIVE_N:
        reasons.append("Five-finger contact was not continuous")
    if max(peaks.values()) > force_abort_n:
        reasons.append("Finger force exceeded existing abort threshold")
    if max_wrist_drift is not None and max_wrist_drift > MAX_WRIST_DRIFT_MM:
        reasons.append("Wrist pose drift exceeded HOLD limit")
    if collision > 0.:
        reasons.append("Abnormal collision detected during HOLD")
    return dict(passed=not reasons, failure_reasons=reasons, samples=samples,
                duration_s=duration, min_clearance_mm=minimum("ball_clearance_mm"),
                max_slip_mm=maximum("relative_slip_mm"),
                max_table_support_n=maximum("ball_table_normal_n"),
                max_wrist_drift_mm=max_wrist_drift,
                peak_finger_normal_n=peaks, abnormal_collision_peak_n=collision)


class HoldScene(WorkbenchScene):
    def after_lift(self):
        self.stage("HOLD", "Wrist target fixed for 2.2 s; five independent fingertip feedback loops remain active")
        self.hold_wrist_pos = self.data.site_xpos[self.wrist].copy()
        self.hold_wrist_rot = self.data.site_xmat[self.wrist].reshape(3, 3).copy()
        for _ in range(round(HOLD_SECONDS/self.dt)):
            self.tick(self.wrap_hand(), LIFT.copy())
            self.alive_in_grasp()
            self.check_hold()

    def hold_clearance_mm(self):
        return self.trace[-1]["ball_clearance_mm"]

    def check_hold(self, require_all_fingers=True):
        row = self.trace[-1]
        if self.hold_clearance_mm() <= MIN_HOLD_CLEARANCE_MM:
            raise RuntimeError("HOLD fruit fell below 40 mm clearance")
        if row["ball_table_normal_n"] >= .02:
            raise RuntimeError("HOLD fruit regained table support")
        if require_all_fingers and (row["tip_count"] < 5 or np.any(self.normal <= ACTIVE_N)):
            raise RuntimeError("HOLD lost continuous five-finger contact")
        drift = np.linalg.norm(self.data.site_xpos[self.wrist]-self.hold_wrist_pos)
        rotation = self.data.site_xmat[self.wrist].reshape(3, 3) @ self.hold_wrist_rot.T
        angle = np.arccos(np.clip((np.trace(rotation)-1)/2, -1., 1.))
        if drift > MAX_WRIST_DRIFT_MM/1000 or angle > MAX_WRIST_ROTATION_RAD:
            raise RuntimeError(f"HOLD wrist drift {1000*drift:.3f} mm / {angle:.4f} rad")


def run(output):
    if (output/"grasp.xml").exists():
        raise FileExistsError(f"Refusing to overwrite existing physical run: {output}")
    cfg = json.loads((HERE/"humanlike_config.json").read_text())
    cfg.update(json.loads((HERE/"approach_scene_config.json").read_text()))
    cfg.update(table_size_m=TABLE_SIZE, table_center_xy_m=TABLE_CENTER,
               table_thickness_m=THICKNESS)
    plan = {key: np.asarray(values) for key, values in
            json.loads((HERE/"grasp_plan.json").read_text()).items()}
    grasp = HoldScene(plan, output, cfg)
    try:
        grasp.execute()
    except RuntimeError as exc:
        grasp.note("failure", str(exc))
    for name, rows in (("grasp_events", grasp.events), ("grasp_contact_force", grasp.forces),
                       ("grasp_contact_pairs", grasp.contacts), ("grasp_trajectory", grasp.trace)):
        write_rows(output/(name+".csv"), rows)
    (output/"scene_geometry.json").write_text(json.dumps(grasp.scene_info, indent=2)+"\n")
    result = metrics(output)
    trajectory = read_rows(output/"grasp_trajectory.csv")
    force = read_rows(output/"grasp_contact_force.csv")
    rows = [{**a, **{f"normal_{d}_n": b[f"normal_{d}_n"] for d in DIGITS}}
            for a, b in zip(trajectory, force, strict=True)]
    hold = evaluate_hold(rows, HOLD_SECONDS, cfg["slip_abort_m"],
                         cfg["abort_force_n"], .02)
    result.update(run_id=output.name, hold=hold,
                  passed=bool(result["complete"] and hold["passed"]))
    (output/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps(dict(run_id=result["run_id"], passed=result["passed"],
                          error=result["error"], hold=result["hold"]), indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
