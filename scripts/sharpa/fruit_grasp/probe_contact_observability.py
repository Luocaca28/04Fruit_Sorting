"""Compare a bounded active loading ramp and a hold on a virtual contact fixture."""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from fruit_sorting.sensing.contact_properties import ContactPropertyEstimator, ProbeSample


DT = .002
SAMPLE_STEPS = 5
FORCE_CEILING_N = .8
TRAVEL_CEILING_M = .00016
RAMP_M = .00014
RAMP_S = .18
SOLREF_SECONDS = (.006, .010, .018)


def fixture(solref):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="{DT}" gravity="0 0 0"/>
      <worldbody>
        <body name="support" pos="0 0 0">
          <joint name="support_slide" type="slide" axis="0 0 1" stiffness="2200" damping="2.2"/>
          <geom name="fruit" size=".030" mass=".15" solref="{solref} 1" priority="1"/>
        </body>
        <body name="probe" pos="0 0 -.0362">
          <joint name="probe_slide" type="slide" axis="0 0 1" damping="4"/>
          <geom name="pad" size=".006" mass=".014"/>
        </body>
      </worldbody>
      <actuator>
        <position joint="probe_slide" kp="5200" kv="12" ctrlrange="0 .002" forcerange="-1 1"/>
      </actuator>
    </mujoco>
    """)


def reaction(model, state, buffer):
    if state.ncon != 1:
        return 0.
    mujoco.mj_contactForce(model, state, 0, buffer)
    return float(buffer[0])


def trial(solref, ramp_m):
    model = fixture(solref)
    state = mujoco.MjData(model)
    force = np.zeros(6)

    def step(command):
        state.ctrl[0] = command
        mujoco.mj_step(model, state)
        mujoco.mj_forward(model, state)
        normal = reaction(model, state, force)
        if normal > FORCE_CEILING_N or np.any(state.warning.number):
            raise RuntimeError("Probe force or solver safety limit crossed")
        return normal

    command = 0.
    while step(command) < .19:
        command += .0005 * DT
        if command > .0012:
            raise RuntimeError("Contact preload could not be established within the travel envelope")
    for _ in range(round(.15 / DT)):
        step(command)
    preload_q = state.qpos.copy()
    estimator = ContactPropertyEstimator()
    rows = []
    for k in range(1, round(.28 / DT) + 1):
        age = k * DT
        normal = step(command + ramp_m * min(1., age / RAMP_S))
        pad_travel = float(state.qpos[1] - preload_q[1])
        if abs(pad_travel) > TRAVEL_CEILING_M:
            raise RuntimeError("Measured pad travel exceeded micro-probe envelope")
        if k % SAMPLE_STEPS:
            continue
        sample = None
        if state.ncon == 1 and normal >= .18:
            contact = state.contact[0]
            # The encoder displacement and velocity of each constrained slide are observable.
            direction = contact.frame[:3] * (1. if contact.geom[0] == model.geom("pad").id else -1.)
            point = contact.pos - state.xpos[model.body("support").id]
            relative_velocity = (state.qvel[1] - state.qvel[0]) * direction[2]
            sample = ProbeSample(normal, tuple(point), tuple(direction), float(relative_velocity))
        result = estimator.update(sample, DT * SAMPLE_STEPS)
        rows.append(dict(time_s=age, force_n=normal, pad_travel_m=pad_travel,
                         relative_travel_m=float((state.qpos[1] - preload_q[1]) - (state.qpos[0] - preload_q[0])),
                         compression_span_m=result.compression_m, stiffness_n_m=result.stiffness_n_m,
                         confidence=result.confidence))
    reliable = [r["stiffness_n_m"] for r in rows if r["confidence"] >= .50]
    return rows, dict(solref_time_s=solref, commanded_travel_m=ramp_m, peak_force_n=max(r["force_n"] for r in rows),
                      max_pad_travel_m=max(abs(r["pad_travel_m"]) for r in rows), reliable_samples=len(reliable),
                      fit_median_n_m=float(np.median(reliable)) if reliable else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for solref in SOLREF_SECONDS:
        for name, travel in (("hold", 0.), ("ramp", RAMP_M)):
            rows, info = trial(solref, travel)
            with (args.output / f"{name}_{solref:.3f}.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            summary.append({**info, "policy": name})
    result = dict(model="Two-slider MuJoCo fixture", estimator="Original loading-window fit", runs=summary,
                  measured_displacement_ceiling_m=TRAVEL_CEILING_M, force_ceiling_n=FORCE_CEILING_N)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
