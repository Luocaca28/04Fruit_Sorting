"""Wrench diagnostics and predeclared recovery criteria for V2 trials."""

import csv
import json

import numpy as np


def records(path):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def values(rows, key):
    return np.array([float(row[key]) if row.get(key) else np.nan for row in rows])


def finite_stat(signal, operation):
    signal = signal[np.isfinite(signal)]
    return float(operation(signal)) if len(signal) else None


def recovered_after_pulse(samples, onset, offset, *, radius_mm=.25, dwell_s=.08):
    time = values(samples, "time_s")
    position = np.array([values(samples, f"fruit_wrist_m_{axis}") for axis in "xyz"]).T
    if not len(position):
        return None
    pre = np.flatnonzero((time < onset) & np.isfinite(position).all(axis=1))
    if not len(pre):
        return None
    distance = 1000. * np.linalg.norm(position - position[pre[-1]], axis=1)
    recover_start = None
    for row, tick, error in zip(samples, time, distance):
        if tick < offset:
            continue
        if tick > offset + .7 or row["phase"] not in {"TRANSPORT", "RECOVERY"}:
            break
        if error <= radius_mm:
            if recover_start is None:
                recover_start = tick
            if tick - recover_start >= dwell_s - 1e-9:
                return float(recover_start - offset)
        else:
            recover_start = None
    return None


def wrench_metrics(trace_folder, folder, raw_path, outcome):
    wrench = records(trace_folder / "wrench_state.csv")
    carry = [row for row in wrench if row["phase"] in {"HOLD", "TRANSPORT"} and row["valid"] == "True"]
    solves = [row for row in wrench if row["solve_us"] and row["status"] != "no_allocation"]
    summary = dict(wrench_solve_samples=len(solves), wrench_balanced=sum(row["status"] == "balanced" for row in solves),
                   wrench_relaxed=sum(row["status"] == "relaxed" for row in solves),
                   wrench_fallbacks=max((int(row["fallback_count"]) for row in solves), default=0),
                   force_residual_n=finite_stat(values(solves, "force_residual_n"), np.mean),
                   torque_residual_nm=finite_stat(values(solves, "torque_residual_nm"), np.mean),
                   observed_force_residual_n=finite_stat(values(carry, "observed_force_residual_n"), np.mean),
                   observed_torque_residual_nm=finite_stat(values(carry, "observed_torque_residual_nm"), np.mean),
                   recovery_time_s=None, recovery_censored=None, regrasp_count=0,
                   first_attempt_success=outcome["success"])
    onset, offset = outcome.get("pulse_start_s"), outcome.get("pulse_end_s")
    if onset is not None and offset is not None:
        recovery = recovered_after_pulse(records(trace_folder / "five_finger_state.csv"), onset, offset)
        summary.update(recovery_time_s=recovery, recovery_censored=recovery is None)

    if "mango_case" in outcome:
        retries = trace_folder / "wrench_geometry.json"
        if retries.exists():
            geometry = json.loads(retries.read_text())
            summary.update(regrasp_count=geometry.get("physical_regrasp_count", 0),
                           first_attempt_success=geometry.get("first_attempt_success", outcome["success"]),
                           pregrasp_replans=geometry.get("pregrasp_replans"),
                           pregrasp_extra_planning_s=geometry.get("extra_wall_s"))
    else:
        events = records(folder / "grasp_events.csv")
        count = sum(event.get("event") == "recovery_rearmed" for event in events)
        summary.update(regrasp_count=count, first_attempt_success=bool(outcome["success"] and not count))
    return summary
