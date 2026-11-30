import csv
import math
from pathlib import Path
import subprocess
import sys

from report_wrench_v2 import DIGITS, read_csv, write_csv


SCRIPT = Path(__file__).with_name("report_trwo_v3.py")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(path, list(dict.fromkeys(key for row in rows for key in row)), rows)


def test_pulse_report_preserves_censoring_and_matches_variants_to_their_parent(tmp_path):
    trials = []
    for seed, strategy, completed in (
        (1, "repaired", True), (1, "ours_v2", False), (1, "ours_v3", True),
        (1, "v3_no_reflex", False), (1, "v2_no_peak", True), (2, "ours_v3", True),
    ):
        path = Path(str(seed)) / strategy
        trace = tmp_path / path
        trials.append(dict(condition="pulse_050", fruit="apple", seed=seed, strategy=strategy,
                           valid=True, success=completed, trace_folder=path, initial_x_m=0, initial_y_m=0,
                           scene_sha256="same-scene", target_sha256="same-target", peak_normal_n=1.5,
                           pulse_delivered=True, pulse_start_s=0.2, pulse_end_s=0.3,
                           recovery_time_s=0.04 if completed else None, recovery_censored=not completed,
                           failure_phase="RECOVERY" if not completed else ""))
        samples = [0.1, 0.2, 0.22, 0.24, 0.3, 0.35, 0.45]
        raw = [dict(time_s=t, phase="TRANSPORT", wrist_quat_w=1., wrist_quat_x=0.,
                    wrist_quat_y=0., wrist_quat_z=0., ball_quat_x=0., ball_quat_y=0.,
                    ball_quat_w=math.cos(math.radians(1.5)) if t == 0.24 else 1.,
                    ball_quat_z=math.sin(math.radians(1.5)) if t == 0.24 else 0., **{
                        f"ball_normal_{digit}_n": (1.5 if t == 0.24 else 1.25) if digit == "thumb" else 0.2
                        for digit in DIGITS}) for t in samples]
        write_rows(trace / "grasp_trajectory.csv", raw)
        sensed = [dict(time_s=t, phase="TRANSPORT", valid=True, effective_fingers=4,
                       sample_interval_s=0.01, net_force_n_z=0.6 if t == 0.24 else 1.,
                       fruit_wrist_m_x=0.001 if t == 0.24 else 0., fruit_wrist_m_y=0., fruit_wrist_m_z=0.,
                       relative_rotation_deg=1.5 if t == 0.24 else 0.5,
                       **{f"{digit}_contact_lost": digit == "thumb" and t == 0.24 for digit in DIGITS})
                  for t in samples]
        write_rows(trace / "five_finger_state.csv", sensed)
        if strategy == "ours_v3":
            reflex = [dict(time_s=t, phase="TRANSPORT", reflex_state="reflex" if 0.22 <= t < 0.3 else "stable",
                           fast_us=5 + i, activation_count=int(t >= 0.22),
                           **{f"{digit}_{signal}": value for digit in DIGITS for signal, value in (
                               ("reflex_risk", 0.8 if t == 0.22 else 0.2),
                               ("delta_n", 0.1 if digit == "thumb" and 0.22 <= t < 0.3 else 0.),
                               ("normal_n", 0.2), ("target_n", 0.3))})
                      for i, t in enumerate(samples)]
            write_rows(trace / "reflex_state.csv", reflex)
    write_rows(tmp_path / "summary.csv", trials)
    result = tmp_path / "report"
    subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), "--output", str(result)], check=True)

    with (result / "pulse_metrics.csv").open(newline="", encoding="utf-8") as stream:
        pulse = {(row["seed"], row["strategy"]): row for row in csv.DictReader(stream)}
    v3 = pulse["1", "ours_v3"]
    assert abs(float(v3["reflex_trigger_delay_s"]) - 0.02) < 1e-9
    assert abs(float(v3["loss_detection_delay_s"]) - 0.04) < 1e-9
    assert abs(float(v3["pulse_compensation_s"]) - 0.08) < 1e-9
    assert float(v3["pulse_min_support_n"]) == 0.6
    assert float(v3["pulse_peak_normal_n"]) == 1.5
    assert abs(float(v3["pulse_max_relative_rotation_deg"]) - 3.) < 1e-9
    assert pulse["1", "ours_v2"]["recovery_time_s"] == ""
    assert pulse["1", "ours_v2"]["recovery_censored"] == "True"
    audit = read_csv(result / "pair_audit.csv")
    assert {row["reference"] for row in audit if row["strategy"] == "v3_no_reflex"} == {"ours_v3"}
    assert {row["reference"] for row in audit if row["strategy"] == "v2_no_peak"} == {"ours_v2"}
    assert {row["strategy"] for row in read_csv(result / "failures.csv")} == {"ours_v2", "v3_no_reflex"}
    assert (result / "pulse_five_fingers_apple_pulse_050_1.svg").is_file()
    assert (result / "pulse_recovery.svg").is_file()
