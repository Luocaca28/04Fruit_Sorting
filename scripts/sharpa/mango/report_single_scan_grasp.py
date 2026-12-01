"""Summarize the archived single-object mango runs and independent image measurements."""
import argparse
import csv
import json
from pathlib import Path

from single_scan_scene import ASSETS

PRIORITIES = {
    "mango_scan_004": (1, "baseline", "68 mm width near the tested 70 mm reference, small contact mismatch"),
    "mango_scan_003": (2, "boundary_trial", "87 mm width and 423 g estimated mass leave little lift margin"),
    "mango_scan_002": (3, "collision_refinement", "narrow cross-section but 125 mm long with local 2.31 mm side mismatch; five-part sensing needs aggregation"),
    "mango_scan_001": (4, "defer", "114 mm wide and 856 g estimated; exceeds the validated size/load envelope"),
}


def load(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def screening():
    for name, (rank, group, reason) in PRIORITIES.items():
        row = load(ASSETS/name/"metadata.json")
        length, width, depth = row["dimensions_m"]
        mass = row["estimated_mass_kg"]
        yield dict(priority=rank, specimen=name, recommendation=group, reason=reason,
                   length_mm=1000*length, width_mm=1000*width, depth_mm=1000*depth,
                   reference_width_mm=70., width_over_reference_mm=1000*width-70.,
                   mass_estimate_g=1000*mass, weight_estimate_N=mass*9.81,
                   nominal_normal_sum_n=4.32, nominal_friction_1_weight_ratio=4.32/(mass*9.81),
                   per_finger_soft_n=2.4, per_finger_abort_n=3.,
                   interior_collision_parts=len(row["collision_files"]),
                   contact_probe_max_mm=row["mujoco_pad_probe_mm"]["max"],
                   grip_side_surface_max_mm=row["fit"]["grip_side_visual_to_collision_mm"]["max"],
                   training_data_permission=row["training_data_permission"])


def image_results(folder):
    measurements = []
    for specimen in PRIORITIES:
        path = folder/specimen
        evaluated = load(path/"evaluation.json")
        decision = load(path/"decision.json")
        row = dict(specimen=specimen, status=evaluated["status"], route=decision["bin"],
                   route_motion_authorized=decision["motion_authorized"], reason=decision["reason"],
                   cultivar="unknown_cultivar", evidence=str(path))
        if evaluated["status"] == "ok":
            row.update(center_error_mm=evaluated["center_error_mm"])
            for i, axis in enumerate(("long_axis", "short_axis", "thickness")):
                row[f"measured_{axis}_mm"] = evaluated[f"{axis}_mm"]
                row[f"projected_truth_{axis}_mm"] = evaluated["true_projected_axes_mm"][i]
                row[f"signed_{axis}_error_mm"] = evaluated["error_mm"][i]
                row[f"signed_{axis}_error_pct"] = evaluated["error_pct"][i]
        measurements.append(row)
    measurements.sort(key=lambda row: row.get("measured_long_axis_mm", float("inf")))
    return measurements


def trial_results(folder):
    for path in sorted(folder.iterdir()):
        if not path.is_dir():
            continue
        if not (path/"metrics.json").is_file():
            if (path/"trial_config.json").is_file():
                settings = load(path/"trial_config.json")
                error_path = path/"interrupted.json"
                issue = load(error_path) if error_path.exists() else {}
                yield dict(run_id=path.name, specimen=settings["specimen"], passed=False,
                           final_state=issue.get("phase", "unrecorded"), failure=issue.get("reason", "Incomplete trial"),
                           synthetic_defect=settings["synthetic_defect"], evidence=str(path))
            continue
        metrics = load(path/"metrics.json")
        hold = metrics.get("hold") or {}
        route = metrics.get("route") or {}
        phase = metrics.get("failure_phase", metrics["final_state"])
        if metrics["error"] and (path/"grasp_events.csv").exists():
            with (path/"grasp_events.csv").open() as stream:
                events = list(csv.DictReader(stream))
            if events and events[-1]["event"] == "failure":
                phase = events[-1]["state"]
        row = dict(run_id=path.name, specimen=metrics["specimen"], synthetic_defect=metrics["synthetic_defect"],
                   decision_bin=route.get("bin"), final_state=phase, passed=metrics["passed"],
                   failure=metrics["error"], samples=metrics["samples"], hold_s=hold.get("duration_s"),
                   hold_passed=hold.get("passed"), hold_min_clearance_mm=hold.get("min_clearance_mm"),
                   hold_max_slip_mm=hold.get("max_slip_mm"), carry_max_slip_mm=metrics.get("max_carry_relative_slip_mm"),
                   max_rotation_deg=metrics.get("max_ball_rotation_deg"),
                   max_nonpad_contact_n=metrics.get("max_nonpad_fruit_contact_n"),
                   max_hand_table_contact_n=metrics.get("max_hand_table_contact_n"),
                   max_hand_bin_contact_n=metrics.get("peak_hand_bin_n"),
                   transport_passed=metrics.get("transport_passed"), placement_passed=metrics.get("placement_passed"),
                   place_peak_table_n=metrics.get("place_peak_table_n"),
                   final_table_support_n=metrics.get("final_table_support_n"), evidence=str(path),
                   video=str(path/"grasp_replay.mp4") if (path/"grasp_replay.mp4").exists() else "")
        row.update({f"peak_{digit}_n": force for digit, force in metrics.get("peak_finger_normal_n", {}).items()})
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--perception-subdir", default="perception_final")
    args = parser.parse_args()
    reports = args.root/"reports"
    reports.mkdir(exist_ok=True)
    write_csv(reports/"priority.csv", list(screening()))
    write_csv(reports/"rgbd_size_errors.csv", image_results(args.root/args.perception_subdir))
    write_csv(reports/"trials.csv", list(trial_results(args.root/"trials")))


if __name__ == "__main__":
    main()
