import csv
import json
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).with_name("report_wrench_v2.py")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_report_retains_failures_and_keeps_mango_cases_paired(tmp_path):
    trials = []
    for case, seed, strategy, success, peak in (
        ("scan_a", 1, "ours_v1", True, 3.0),
        ("scan_a", 1, "ours_v2", True, 1.0),
        ("scan_a", 2, "ours_v1", True, 3.0),
        ("scan_a", 2, "ours_v2", False, 1.5),
        ("scan_b", 1, "ours_v1", True, 4.0),
        ("scan_b", 1, "ours_v2", True, 3.0),
    ):
        trace = Path(case) / str(seed) / strategy
        raw = [{"time_s": 0.0, "phase": "WRAP", **{
            f"ball_normal_{digit}_n": peak if digit == "thumb" else 0.0
            for digit in ("thumb", "index", "middle", "ring", "pinky")
        }}]
        if success:
            raw.append({**raw[0], "time_s": 0.1, "phase": "LIFT", "ball_normal_thumb_n": 0.25})
        write_csv(tmp_path / trace / "trajectory.csv", raw)
        if strategy == "ours_v2":
            allocation = dict(
                time_s=0.0, phase="WRAP", force_residual_n=0.2, torque_residual_nm=0.1,
                observed_force_residual_n=0.3, observed_torque_residual_nm=0.1, solve_us=500,
                status="solved", peak_target_n=1.0,
            )
            write_csv(tmp_path / trace / "wrench_state.csv", [allocation, {**allocation, "time_s": 0.01, "solve_us": ""}])
        trials.append(dict(condition="standard", fruit="mango", mango_case=case, seed=seed,
                           strategy=strategy, valid=True, success=success, peak_normal_n=peak,
                           failure_phase="" if success else "WRAP", trace_folder=str(trace)))

    write_csv(tmp_path / "summary.csv", trials)
    output = tmp_path / "report"
    subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), "--output", str(output)], check=True)

    paired = read_csv(output / "paired_summary.csv")
    metrics = {(r["mango_case"], r["population"], r["phase"], r["metric"]): r for r in paired}
    peak = metrics["scan_a", "all_matched", "WRAP", "peak_normal_n"]
    assert (int(peak["n"]), float(peak["median_delta"]), float(peak["sign_p"])) == (2, -1.75, 0.5)
    assert metrics["scan_a", "both_completed", "WRAP", "peak_normal_n"]["n"] == "1"
    assert metrics["scan_a", "all_matched", "LIFT", "peak_normal_n"]["n"] == "1"
    assert metrics["scan_b", "all_matched", "WRAP", "peak_normal_n"]["median_delta"] == "-1.0"
    assert [r["failure_phase"] for r in read_csv(output / "failures.csv")] == ["WRAP"]
    assert (output / "mango_generalization.svg").is_file()
    assert all((r["samples"], r["solver_calls"], r["force_residual_n_n"], r["observed_force_residual_n_n"])
               == ("2", "1", "1", "2") for r in read_csv(output / "wrench_allocations.csv"))


def test_hash_mismatch_excludes_matched_metrics(tmp_path):
    trials = [dict(condition="standard", fruit="tomato", seed=1, strategy=strategy,
                   trace_folder=strategy, valid=True, success=True, scene_sha256=strategy)
              for strategy in ("ours_v1", "ours_v2")]
    write_csv(tmp_path / "summary.csv", trials)
    output = tmp_path / "report"
    subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), "--output", str(output)], check=True)

    assert read_csv(output / "paired_summary.csv") == []
    assert read_csv(output / "pair_audit.csv")[0]["mismatched_fields"] == "scene_sha256"
    assert len(read_csv(output / "aggregate.csv")) == 2


def test_stress_report_uses_nested_condition_and_delivered_recovery(tmp_path):
    trials = [dict(condition=condition, fruit="tomato", seed=1, strategy=strategy,
                   trace_folder=strategy, valid=True, success=True, peak_normal_n=1.0,
                   pulse_delivered=condition == "load" and strategy == "ours_v2", pulse_peak_delta_mm=0.1,
                   recovery_time_s=0.1)
              for condition in ("standard", "load", "reduced") for strategy in ("ours_v1", "ours_v2")]
    write_csv(tmp_path / "summary.csv", trials)
    config = {"suite": {"conditions": {"standard": {}, "load": {"pulse": {"force_world_n": [0.0, -0.35, 0.0]}},
                                     "reduced": {"model": {"sliding_scale": 0.7}}}}}
    (tmp_path / "experiment_config.json").write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "report"
    subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), "--output", str(output)], check=True)

    pulse = (output / "pulse_sweep_tomato.svg").read_text(encoding="utf-8")
    friction = (output / "friction_sweep_tomato.svg").read_text(encoding="utf-8")
    assert "0.35 −y" in pulse
    assert "0.7" in friction
    assert all(r["metric"] != "recovery_time_s" for r in read_csv(output / "paired_deltas.csv"))
