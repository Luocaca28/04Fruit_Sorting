"""Independently check and summarize Day 4 and Day 5 run artifacts."""
import argparse
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fruit_sorting.simulation.fruit_models import catalog
from grasp_roll_v2 import DIGITS, mujoco, read_rows, write_rows
from multifruit_grasp import save_json

GROUND_RUNS = {"apple_06", "orange_03", "tomato_03"}

STAGES = ("OPEN_APPROACH", "ALIGN_ABOVE", "SIZE_ESTIMATE", "PRESHAPE_AND_CLOSE", "PROBE",
          "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE", "LIFT", "HOLD",
          "TRANSPORT", "PLACE", "RELEASE", "RETREAT")


def verification(folder, metric):
    events = read_rows(folder/"grasp_events.csv")
    rows = read_rows(folder/"grasp_trajectory.csv")
    force = read_rows(folder/"grasp_contact_force.csv")
    times = np.array([float(row["time_s"]) for row in rows])
    model = mujoco.MjModel.from_xml_path(str(folder/"grasp.xml"))
    spec = catalog()[metric["fruit"]]
    physical = json.loads((folder/"fruit_parameters.json").read_text())
    body = model.body("test_fruit")
    geom = model.geom("fruit_collision")
    assert (model.nu, model.nsensor, model.neq) == (29, 5, 0)
    assert model.joint("fruit_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
    np.testing.assert_allclose(model.opt.gravity, [0., 0., -9.81], atol=1e-12)
    np.testing.assert_allclose(body.mass, [spec["mass_kg"]])
    np.testing.assert_allclose(body.inertia, physical["principal_inertia_kg_m2"])
    expected_axes = spec["axes_m"]
    collision_axes = np.repeat(geom.size[0], 3) if geom.type[0] == mujoco.mjtGeom.mjGEOM_SPHERE else geom.size
    np.testing.assert_allclose(collision_axes, expected_axes)
    np.testing.assert_allclose(geom.friction, spec["pad_friction"])
    pairs = np.flatnonzero((model.pair_geom1 == geom.id) | (model.pair_geom2 == geom.id))
    assert len(pairs) == 1
    np.testing.assert_allclose(model.pair_friction[pairs[0]], spec["table_friction"])
    np.testing.assert_allclose(np.diff(times), model.opt.timestep, rtol=0., atol=1e-11)
    assert len(force) == len(rows) == metric["samples"]
    assert all(a["phase"] == b["state"] and float(a["time_s"]) == float(b["time_s"])
               for a, b in zip(rows, force, strict=True))
    assert tuple(row["state"] for row in events if row["event"] == "enter") == STAGES
    assert events[-1]["event"] == "complete"
    hold = [row for row in rows if row["phase"] == "HOLD"]
    assert len(hold) == 1100 and min(int(r["tip_count"]) for r in hold) == 5
    assert min(float(r["ball_clearance_mm"]) for r in hold) > 40.
    assert max(float(r["ball_table_normal_n"]) for r in hold) < .02
    assert max(float(r["relative_slip_mm"]) for r in hold) < 11.
    assert max(float(r["ball_table_normal_n"]) for r in rows if r["phase"] == "TRANSPORT") < .02
    assert .85*spec["mass_kg"]*9.81 < float(rows[-1]["ball_table_normal_n"])
    assert abs(float(rows[-1]["ball_clearance_mm"])) < 1.
    assert max(float(row["sphere_speed_m_s"]) for row in rows[-110:]) < .0005
    assert all(float(row[key]) <= 1e-6 for row in rows for key in
               ("hand_self_normal_n", "hand_table_normal_n", "ball_nonpad_normal_n"))
    for digit in DIGITS:
        peak = max(float(r[f"normal_{digit}_n"]) for r in force)
        np.testing.assert_allclose(peak, metric["peak_finger_normal_n"][digit])
        assert peak <= spec["abort_force_n"]
    if folder.name in ("apple_06", "apple_clearance"):
        assert not any(int(row["tip_count"]) for row in rows if row["phase"] == "RETREAT")
    if metric["mode"] == "vision":
        target = json.loads((folder/"grasp_target.json").read_text())
        inferred, = json.loads((folder/"camera/detections.json").read_text())["detections"]
        assert target["source"] == "RGB-D" and target["label"] == inferred["label"]
        np.testing.assert_array_equal(target["center_m"], inferred["center_world_m"])
        np.testing.assert_array_equal(target["axes_m"], inferred["axes_m"])
        planning = mujoco.MjModel.from_xml_path(str(folder/"planning.xml"))
        np.testing.assert_allclose(planning.key("home").qpos[29:32], target["center_m"])
        np.testing.assert_allclose(planning.geom("fruit_collision").size, target["axes_m"])
        assert any(row["state"] == "SIZE_ESTIMATE" and row["reason"] == "RGB-D" for row in events)
    return force


def export_model(folder, destination):
    destination.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(folder/"grasp.xml")
    for mesh in tree.findall("./asset/mesh[@file]"):
        mesh.set("file", os.path.relpath((folder/mesh.get("file")).resolve(strict=True), destination))
    for image in folder.glob("wood_*.png"):
        shutil.copyfile(image, destination/image.name)
    shutil.copyfile(folder/"fruit_parameters.json", destination/"parameters.json")
    path = destination/"scene.xml"
    tree.write(path, encoding="utf-8", xml_declaration=True)
    mujoco.MjModel.from_xml_path(str(path))


def plot_forces(traces, path):
    fig, axes = plt.subplots(len(DIGITS), 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    colors = dict(apple="#983557", orange="#cd7619", tomato="#087d78")
    for trace, label in traces:
        hold = [float(row["time_s"]) for row in trace if row["state"] == "HOLD"]
        if not hold:
            continue
        time = np.array([float(row["time_s"]) for row in trace])-hold[0]
        for digit, ax in zip(DIGITS, axes, strict=True):
            ax.plot(time, [float(row[f"normal_{digit}_n"]) for row in trace],
                    color=colors[label], label=label.title(), linewidth=1.15)
            ax.set_ylabel(f"{digit.title()} (N)")
            ax.grid(alpha=.2)
    for ax in axes:
        ax.axvspan(0., 2.2, color="#789dae", alpha=.16, linewidth=0)
    axes[0].legend(loc="upper left", ncols=3)
    axes[-1].set_xlabel("Time relative to first HOLD sample (s)")
    fig.suptitle("Panda + Sharpa Wave, ground truth mode • Five fingertip normal forces")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def row_for(group, folder, m):
    return dict(group=group, run_id=folder.name, fruit=m["fruit"], passed=m["passed"],
                error=m.get("error") or "; ".join(m.get("failure_reasons", [])),
                samples=m.get("samples", m.get("physics_samples")),
                prelift_xy_mm=m.get("max_pre_lift_xy_shift_mm"),
                hold_s=m.get("hold", {}).get("duration_s"),
                hold_min_clearance_mm=m.get("hold", {}).get("min_clearance_mm"),
                hold_max_slip_mm=m.get("hold", {}).get("max_slip_mm"),
                transport_max_slip_mm=m.get("transport_max_slip_mm"),
                place_peak_table_n=m.get("place_peak_table_n"),
                retreat_peak_pad_n=m.get("retreat_peak_pad_n"),
                nonpad_n=m.get("max_nonpad_fruit_contact_n"),
                hand_table_n=m.get("max_hand_table_contact_n"),
                hand_self_n=m.get("max_self_contact_n"),
                **{f"peak_{d}_n": m.get("peak_finger_normal_n", {}).get(d) for d in DIGITS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    reports = root/"reports"
    reports.mkdir(exist_ok=True)
    all_runs, verified, traces = [], [], []
    for group in ("grasp_trials", "vision_grasp"):
        for folder in sorted(p for p in (root/group).iterdir() if p.is_dir()):
            path = folder/"metrics.json"
            if not path.exists():
                labels = folder.name.split("_")
                m = dict(fruit=labels[0], passed=False, error="Setup failed before metrics could be written")
            else:
                m = json.loads(path.read_text())
            all_runs.append(row_for(group, folder, m))
            if m["passed"]:
                trace = verification(folder, m)
                verified.append(f"{group}/{folder.name}")
                if group == "grasp_trials" and folder.name in GROUND_RUNS:
                    traces.append((trace, m["fruit"]))
                    export_model(folder, root/"fruit_models"/m["fruit"])
    write_rows(reports/"grasp_experiments.csv", all_runs)
    plot_forces(traces, reports/"five_finger_comparison.png")
    save_json(reports/"verified_runs.json", verified)
    print(f"Verified {len(verified)} complete physics runs")


if __name__ == "__main__":
    main()
