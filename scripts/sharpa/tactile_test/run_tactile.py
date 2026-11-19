"""Measure calibrated fingertip forces, then test independent force-triggered closure."""

import argparse
import csv
import json
import math

from scene import DIGITS, DYNAMIC_FLEX, DYNAMIC_LIFT, MODEL_XML, OUT, RADIUS, SceneBuilder, home_data, mujoco, np
from motion_test import local_mount
from render_utils import Image, wrist_view


EFFECTIVE_N = .008


def smooth(x):
    return x**3 * (10 + x * (-15 + 6 * x))


def write_csv(path, rows):
    with path.open("w", newline="") as output:
        if rows:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def site_contains(data, model, name, point):
    site = model.site(name)
    location = data.site(name)
    local = location.xmat.reshape(3, 3).T @ (point - location.xpos)
    if site.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE:
        local[2] -= np.clip(local[2], -site.size[1], site.size[1])
    elif site.type[0] != mujoco.mjtGeom.mjGEOM_SPHERE:
        raise ValueError(f"Unknown sensor site shape on {name}")
    return bool(np.linalg.norm(local) <= site.size[0] + 1e-10)


class Trial:
    def __init__(self, builder, name, digits, *, dynamic=False):
        self.builder = builder
        self.name, self.digits = name, tuple(digits)
        self.scene, self.model = builder.build(name, digits, dynamic=dynamic)
        m = self.model
        self.data = home_data(m)
        self.dt = m.opt.timestep
        self.arm_reference = self.data.qpos[:7].copy()
        self.mount = local_mount(self.data)
        self.colliders = {m.geom(tip.collider).id: digit for digit, tip in builder.tips.items()}
        self.spheres = {m.geom(f"sphere_{digit}").id: digit for digit in self.digits}
        self.pad = {digit: gid for gid, digit in self.colliders.items()}
        self.probe = {digit: gid for gid, digit in self.spheres.items()}
        self.sensor_adr = {digit: m.sensor(tip.sensor).adr[0] for digit, tip in builder.tips.items()}
        self.robot_joints = m.actuator_trnid[:, 0]
        self.qadr = m.jnt_qposadr[self.robot_joints]
        self.vadr = m.jnt_dofadr[self.robot_joints]
        self.steps = 0
        self.rows, self.events, self.snapshots = [], [], []
        hand_geoms = [i for i in range(m.ngeom)
                      if m.geom_contype[i] and m.body(int(m.geom_bodyid[i])).name.startswith("wave_")]
        self.initial_gap = {
            digit: min(mujoco.mj_geomDistance(m, self.data, geom, gid, 1., None)
                       for geom in hand_geoms) * 1000
            for gid, digit in self.spheres.items()
        }
        if any(gap <= 2 for gap in self.initial_gap.values()) or self.data.ncon != 0:
            raise RuntimeError(f"{name}: invalid initial sphere clearances {self.initial_gap}")
        self.sample("initial")

    def label(self, gid):
        g = self.model.geom(gid)
        return g.name or f"{self.model.body(int(g.bodyid[0])).name}@geom{gid}"

    def sample(self, phase):
        m, d = self.model, self.data
        raw = dict.fromkeys(DIGITS, 0.)
        all_tip = raw.copy()
        tangent = raw.copy()
        count = dict(effective_tip_contacts=0, sphere_contacts=0, hand_self_contacts=0)
        labels = []
        worst = 0.
        unexpected = []
        for k, contact in enumerate(d.contact):
            i, j = (int(g) for g in contact.geom)
            involved_tips = [self.colliders[g] for g in (i, j) if g in self.colliders]
            involved_probes = [self.spheres[g] for g in (i, j) if g in self.spheres]
            hand = [m.body(int(m.geom_bodyid[g])).name.startswith("wave_") for g in (i, j)]
            ft = np.zeros(6)
            mujoco.mj_contactForce(m, d, k, ft)
            pair = f"{self.label(i)} / {self.label(j)}"
            labels.append(pair)
            effective = ft[0] >= EFFECTIVE_N and int(contact.efc_address) >= 0
            if involved_probes:
                count["sphere_contacts"] += 1
            if all(hand):
                count["hand_self_contacts"] += 1
                kind = "hand_self"
            elif involved_tips and involved_probes:
                kind = "sphere_tip"
                count["effective_tip_contacts"] += int(effective)
            elif any(hand):
                kind = "hand_other"
            else:
                kind = "scene"
            if kind == "sphere_tip" and involved_tips != involved_probes:
                unexpected.append(f"wrong sphere for {pair}")
            if effective and kind in ("hand_self", "hand_other"):
                unexpected.append(pair)
            depth = max(0., -float(contact.dist)) * 1000
            if any(hand):
                worst = max(worst, depth)

            tool_tip = self.builder.tips[involved_tips[0]] if involved_tips else None
            self.events.append(dict(
                time_s=d.time, phase=phase, geom_a=self.label(i), geom_b=self.label(j), kind=kind,
                solver_row=int(contact.efc_address), effective=int(effective), distance_m=contact.dist,
                normal_n=ft[0], tangent1_n=ft[1], tangent2_n=ft[2],
                contact_x_m=contact.pos[0], contact_y_m=contact.pos[1], contact_z_m=contact.pos[2],
                inside_original_site=int(site_contains(d, m, tool_tip.reference_site, contact.pos)) if tool_tip else "",
                inside_calibrated_site=int(site_contains(d, m, tool_tip.zone, contact.pos)) if tool_tip else "",
            ))
            for digit in involved_tips:
                all_tip[digit] += ft[0]
                if kind == "sphere_tip":
                    raw[digit] += ft[0]
                    tangent[digit] += np.linalg.norm(ft[1:3])

        row = dict(time_s=d.time, phase=phase, ncon=d.ncon, **count,
                   contact_pairs=" | ".join(labels), max_hand_penetration_mm=worst)
        for digit in DIGITS:
            row[f"touch_{digit}_n"] = float(d.sensordata[self.sensor_adr[digit]])
            row[f"sphere_normal_{digit}_n"] = raw[digit]
            row[f"all_tip_normal_{digit}_n"] = all_tip[digit]
            row[f"sphere_tangent_norm_sum_{digit}_n"] = tangent[digit]
        for a, joint in enumerate(self.robot_joints):
            name = m.joint(int(joint)).name
            row[f"qpos_{name}_rad"] = d.qpos[self.qadr[a]]
            row[f"qvel_{name}_rad_s"] = d.qvel[self.vadr[a]]
            row[f"ctrl_{m.actuator(a).name}_rad"] = d.ctrl[a]
        for gid, digit in self.spheres.items():
            body = int(m.geom_bodyid[gid])
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            for j, axis in enumerate("xyz"):
                row[f"sphere_{digit}_{axis}_m"] = d.xpos[body, j]
                row[f"sphere_{digit}_v{axis}_m_s"] = velocity[3+j]
        self.rows.append(row)
        self.snapshots.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
        if unexpected or worst > 1.5:
            raise RuntimeError(f"{self.name} at {d.time:.3f} s: {unexpected}, penetration {worst:.3f} mm")

    def step(self, phase, target):
        m, d = self.model, self.data
        lo = np.maximum(m.actuator_ctrlrange[:, 0], m.jnt_range[self.robot_joints, 0])
        hi = np.minimum(m.actuator_ctrlrange[:, 1], m.jnt_range[self.robot_joints, 1])
        if not np.isfinite(target).all() or np.any(target < lo - 1.e-10) or np.any(target > hi + 1.e-10):
            raise RuntimeError(f"{phase}: command outside official range")
        d.ctrl[:] = target
        mujoco.mj_step(m, d)
        # Compute contacts, forces and sensors at the same time as the logged position.
        mujoco.mj_forward(m, d)
        self.steps += 1
        if (not np.isclose(d.time, self.steps * self.dt) or np.any(d.warning.number)
                or not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.sensordata, d.actuator_force))):
            raise RuntimeError(f"{self.name}: unstable state at step {self.steps}")
        if (np.any(d.qpos[self.qadr] < m.jnt_range[self.robot_joints, 0] - .002)
                or np.any(d.qpos[self.qadr] > m.jnt_range[self.robot_joints, 1] + .002)
                or np.any(d.actuator_force < m.actuator_forcerange[:, 0] - 1e-8)
                or np.any(d.actuator_force > m.actuator_forcerange[:, 1] + 1e-8)
                or np.max(np.abs(d.qvel[self.vadr])) > 8
                or np.max(np.abs(d.qpos[:7] - self.arm_reference)) > .025
                or np.max(np.abs(local_mount(d) - self.mount)) > 1e-8):
            raise RuntimeError(f"{self.name}: unsafe joint, actuator, or mount state at step {self.steps}")
        self.sample(phase)

    def segment(self, name, duration, end):
        start = self.data.ctrl.copy()
        count = round(duration / self.dt)
        for step in range(1, count + 1):
            self.step(name, start + smooth(step / count) * (end - start))

    def export(self):
        write_csv(OUT / f"{self.name}_samples.csv", self.rows)
        write_csv(OUT / f"{self.name}_contacts.csv", self.events)

    def validate(self, *, dynamic=False):
        times = np.array([r["time_s"] for r in self.rows])
        quiet = np.array([r["phase"] in ("initial", "baseline") for r in self.rows])
        summary = {"scene": str(self.scene), "steps": self.steps, "initial_gap_mm": self.initial_gap,
                   "peak_penetration_mm": max(r["max_hand_penetration_mm"] for r in self.rows), "digits": {}}
        for digit in DIGITS:
            touch = np.array([r[f"touch_{digit}_n"] for r in self.rows])
            raw = np.array([r[f"sphere_normal_{digit}_n"] for r in self.rows])
            all_tip = np.array([r[f"all_tip_normal_{digit}_n"] for r in self.rows])
            error = float(np.max(np.abs(all_tip - touch)))
            pair_error = float(np.max(np.abs(raw - touch)))
            if error > 1e-6 or pair_error > 1e-6:
                raise RuntimeError(f"{self.name}: sensor coverage discrepancy on {digit}: "
                                   f"{error:.6f} N all contacts, {pair_error:.6f} N sphere contacts")
            if np.max(np.abs(touch[quiet])) > 1.e-6:
                raise RuntimeError(f"{self.name}: nonzero baseline force on {digit}")
            use = np.flatnonzero(raw >= EFFECTIVE_N)
            if digit in self.digits:
                if len(use) < (2 if dynamic else 30) or np.max(touch) < .04:
                    raise RuntimeError(f"{self.name}: {digit} did not detect a sustained effective contact")
                window = .035 if dynamic else .30
                if use[0] == 0 or np.max(np.abs(touch[:use[0]])) >= EFFECTIVE_N:
                    raise RuntimeError(f"{self.name}: {digit} had no quiet approach")
                if max(np.max(touch[times >= times[-1]-window]), np.max(raw[times >= times[-1]-window])) > 1.e-6:
                    raise RuntimeError(f"{self.name}: {digit} did not release")
            elif np.max(np.abs(touch)) > 1.e-6:
                raise RuntimeError(f"{self.name}: inactive finger {digit} responded")
            site_pair = [e for e in self.events if e["kind"] == "sphere_tip" and e["effective"]
                         and self.builder.tips[digit].collider in (e["geom_a"], e["geom_b"])]
            summary["digits"][digit] = {
                "touch_peak_n": float(np.max(touch)), "raw_normal_peak_n": float(np.max(raw)),
                "max_touch_vs_raw_n": error,
                "max_touch_vs_sphere_normal_n": pair_error,
                "peak_tangent_norm_sum_n": max(r[f"sphere_tangent_norm_sum_{digit}_n"] for r in self.rows),
                "first_force_time_s": None if not len(use) else float(times[use[0]]),
                "last_force_time_s": None if not len(use) else float(times[use[-1]]),
                "final_force_n": float(touch[-1]), "effective_samples": len(use),
                "effective_contact_points_outside_original_site": sum(not e["inside_original_site"] for e in site_pair),
                "effective_contact_points_outside_calibrated_site": sum(not e["inside_calibrated_site"] for e in site_pair),
            }
        return summary


def index_calibration(trial):
    b = trial.builder
    home, close = b.home.ctrl, b.closure["index"]
    trial.segment("baseline", .35, home)
    trial.segment("approach", 2.0, home + .585 * close)
    trial.segment("loading", 1.25, home + .64 * close)
    trial.segment("hold", .55, home + .64 * close)
    trial.segment("release", 1.35, home)
    trial.segment("post", .65, home)
    return trial.validate()


def feedback(trial, threshold):
    b, d, dt = trial.builder, trial.data, trial.dt
    home = b.home.ctrl
    delays = dict(zip(DIGITS, (.8, 0., .2, .37, .5), strict=True))
    progress = dict.fromkeys(DIGITS, 0.)
    first_touch, latched = {}, {}
    slowed_steps = dict.fromkeys(DIGITS, 0)
    trial.segment("baseline", .35, home)
    for _ in range(round((5.30-.35) / dt)):
        for digit in DIGITS:
            elapsed = d.time - .35 - delays[digit]
            if elapsed < 0:
                continue
            force = float(d.sensordata[trial.sensor_adr[digit]])
            if force >= EFFECTIVE_N:
                first_touch.setdefault(digit, d.time)
            if force >= threshold and digit not in latched:
                latched[digit] = dict(time_s=d.time, force_n=force, closure_fraction=progress[digit])
            if digit in latched:
                # Once latched, only hold or back off. Never increase this digit's closure.
                if force > threshold + .05:
                    progress[digit] = max(0., progress[digit] - .05*dt)
            else:
                gap = mujoco.mj_geomDistance(trial.model, d, trial.pad[digit], trial.probe[digit], .04, None)
                speed = .027 if digit in first_touch else (.078 if gap < .007 else .31)
                slowed_steps[digit] += int(digit in first_touch)
                progress[digit] = min(.72, progress[digit] + dt * speed * smooth(min(elapsed/.18, 1)))
        target = home + sum(progress[digit] * b.closure[digit] for digit in DIGITS)
        trial.step("feedback", target)
    trial.segment("release", 1.40, home)
    trial.segment("post", .50, home)
    summary = trial.validate()
    if len(latched) != len(DIGITS) or not all(slowed_steps.values()):
        raise RuntimeError(f"Threshold or slow phase not reached for all fingers: {latched}, {slowed_steps}")
    # Verify logged commands never close further after the per-digit threshold.
    for digit, stop in latched.items():
        a = next(a for a, delta in enumerate(b.closure[digit]) if abs(delta) > .25)
        key = f"ctrl_{trial.model.actuator(a).name}_rad"
        fractions = [(r[key] - home[a]) / b.closure[digit][a] for r in trial.rows
                     if r["time_s"] > stop["time_s"] and r["phase"] == "feedback"]
        if max(fractions) > stop["closure_fraction"] + 1e-10 or np.any(np.diff(fractions) > 1e-10):
            raise RuntimeError(f"{digit} kept closing after latching")
    summary.update(
        threshold_n=threshold, slowed_steps=slowed_steps, latch=latched,
        independent_freeze_span_s=max(r["time_s"] for r in latched.values())
                                  - min(r["time_s"] for r in latched.values()),
    )
    if summary["independent_freeze_span_s"] < .04:
        raise RuntimeError("Did not demonstrate distinct per-finger latches")
    return summary


def dynamic_sphere(trial):
    b = trial.builder
    initial = b.home.ctrl + DYNAMIC_FLEX * b.closure["index"]
    trial.segment("free_fall", .10, initial)
    trial.segment("withdraw", .14, b.home.ctrl + .42 * b.closure["index"])
    trial.segment("post", .035, trial.data.ctrl.copy())
    summary = trial.validate(dynamic=True)
    p = np.array([[row[f"sphere_index_{axis}_m"] for axis in "xyz"] for row in trial.rows])
    summary["sphere_displacement_mm"] = float(np.linalg.norm(p[-1] - p[0]) * 1000)
    summary["sphere_mass_kg"] = float(trial.model.body("probe_index").mass[0])
    summary["sphere_lift_from_fixed_fixture_m"] = DYNAMIC_LIFT
    if summary["sphere_displacement_mm"] < 10:
        raise RuntimeError("The free-joint sphere did not move")
    return summary


def frames_for_index(trial):
    m, d = trial.model, home_data(trial.model)
    for link in range(7):
        m.geom_group[m.geom_bodyid == m.body(f"link{link}").id] = 5
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    camera = wrist_view(m, d, "wave_wrist_site", (1, -1.0, -.12), .33)
    # A constant offset keeps both the contact and the neighboring fingers in frame.
    sphere = d.geom("sphere_index").xpos
    camera.lookat[:] = camera.lookat*.65 + sphere*.35
    force = np.array([r["sphere_normal_index_n"] for r in trial.rows])
    first = int(np.flatnonzero(force >= EFFECTIVE_N)[0])
    views = {"index_before_contact": max(0, first - round(1.05/trial.dt)),
             "index_during_contact": int(np.argmax(force)), "index_after_release": len(force)-1}
    with mujoco.Renderer(m, width=960, height=720) as renderer:
        for name, i in views.items():
            d.qpos[:], d.qvel[:], d.ctrl[:] = trial.snapshots[i]
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=camera, scene_option=options)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            Image.fromarray(renderer.render()).save(OUT / f"{name}.png")


def plot_results(calibration, multi=None, summary=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(trial, key):
        return np.asarray([r[key] for r in trial.rows])

    t = series(calibration, "time_s")
    phase = series(calibration, "phase")
    touch = series(calibration, "touch_index_n")
    raw = series(calibration, "sphere_normal_index_n")
    fig, ax = plt.subplots(figsize=(10.5, 4.4), layout="constrained")
    for label, color in (("approach", "#f1f3f5"), ("loading", "#ffe8cc"),
                         ("hold", "#ffc078"), ("release", "#d0ebff"), ("post", "#f1f3f5")):
        selection = t[phase == label]
        ax.axvspan(selection[0], selection[-1], facecolor=color, alpha=.52, label=label.capitalize())
    ax.plot(t, touch, color="#0057a3", linewidth=2.3, label="Index touch")
    ax.plot(t, raw, "--", color="#182531", linewidth=1.1, label="Filtered contact normal")
    first = t[np.flatnonzero(raw >= EFFECTIVE_N)[0]]
    ax.axvline(first, color="#cf4b20", linestyle=":", linewidth=1.6)
    ax.annotate(f"First effective contact\n{first:.3f} s", (first, .025),
                xytext=(first+.18, max(raw)*.42), arrowprops={"arrowstyle": "->"})
    ax.set(xlabel="Simulation time (s)", ylabel="Normal force (N)", title="Index calibration with a fixed sphere")
    ax.grid(alpha=.22)
    ax.legend(ncols=3, fontsize=8, loc="upper left")
    fig.savefig(OUT / "index_force_curve.png", dpi=160)
    plt.close(fig)
    if multi is None:
        return
    t = series(multi, "time_s")
    fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
    for digit in DIGITS:
        line, = ax.plot(t, series(multi, f"touch_{digit}_n"), label=digit.capitalize(), linewidth=1.8)
        stop = summary["latch"][digit]
        ax.scatter([stop["time_s"]], [stop["force_n"]], color=line.get_color(), s=26, zorder=4)
    ax.axhline(summary["threshold_n"], color="#666666", linestyle="--", label="Stop threshold")
    start = t[series(multi, "phase") == "release"][0]
    ax.axvspan(start, start+1.4, color="#d0ebff", alpha=.40, label="Release")
    ax.set(xlabel="Simulation time (s)", ylabel="Touch force (N)",
           title="Five independent fixed probes and force-triggered closure")
    ax.grid(alpha=.22)
    ax.legend(ncols=4, fontsize=9)
    fig.savefig(OUT / "five_finger_force_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-only", action="store_true", help="Run just the first calibration")
    parser.add_argument("--threshold-n", type=float, default=.35, help="Per-finger simulated stop trigger in newtons")
    args = parser.parse_args()
    if not math.isfinite(args.threshold_n) or args.threshold_n <= EFFECTIVE_N:
        parser.error("--threshold-n must be finite and above the effective contact cutoff")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "source_model": str(MODEL_XML), "mujoco_version": mujoco.__version__,
        "probe_radius_m": RADIUS, "effective_force_cutoff_n": EFFECTIVE_N,
        "trials": {},
        "threshold_reason": "Low simulated force step, readily above the contact cutoff and below the "
                            "fixed-index calibration peak; a latch trigger, not a hard force cap.",
    }
    active = None
    trial = None
    try:
        builder = SceneBuilder()
        report["sensor_inventory"] = builder.tip_inventory()
        for name, digits, function in [
            ("index_fixed", ("index",), index_calibration),
            *([] if args.index_only else [
                ("five_fixed", DIGITS, lambda t: feedback(t, args.threshold_n)),
                ("index_dynamic", ("index",), dynamic_sphere),
            ]),
        ]:
            active = name
            trial = None
            trial = Trial(builder, name, digits, dynamic=name == "index_dynamic")
            print(f"{name}: initial hand clearance (mm) {trial.initial_gap}", flush=True)
            result = function(trial)
            report["trials"][name] = result
            trial.export()
            peaks = {digit: round(result["digits"][digit]["touch_peak_n"], 4) for digit in digits}
            print(f"{name}: PASS, {trial.steps} steps, peak touch (N) {peaks}", flush=True)
            if name == "index_fixed":
                calibration = trial
                frames_for_index(calibration)
                plot_results(calibration)
            elif name == "five_fixed":
                plot_results(calibration, trial, result)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", failed_trial=active, error=str(error))
        if trial is not None:
            trial.export()
        raise
    finally:
        filename = "index_calibration_report.json" if args.index_only else "tactile_report.json"
        (OUT / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
