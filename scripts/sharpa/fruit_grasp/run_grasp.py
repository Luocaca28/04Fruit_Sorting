"""Run a single free-sphere grasp with the original Panda–Wave actuators."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "tactile_test")]
from scene import DIGITS, MODEL_XML, SITE_PAD, SceneBuilder, fmt, home_data, mujoco
from render_utils import Image, OUTPUT, orbit_camera
from run_tactile import smooth


OUT = OUTPUT / "fruit_grasp"
RADIUS = .035
TRIGGER = .35
SUPPORT_TARGETS = np.array([1.65, .80, .76, .80, .95])
APPROACH_PROGRESS = np.array([-.105, -.075, -.075, -.075, -.075])
RELEASE_PROGRESS = np.array([-.30, -.075, -.075, -.075, -.075])
FRUIT_SOLREF = (.009, 1.)  # Contact time constant (s) and damping ratio.
LOAD_RAMP_S = .65
REGIMES = (
    ("adaptive", .15, 1., 1.),
    ("baseline", .15, 1., 1.),
    ("mass_180g", .18, 1., 1.),
    ("friction_065", .15, .65, 1.),
    ("speed_130pct", .15, 1., 1.30),
    ("ramped", .15, 1., 1.),
)


def build(path, plan, builder, mass, friction):
    # Reuse the calibrated fingertip capsules and the combination's actual geoms.
    tree = ET.parse(MODEL_XML)
    root = tree.getroot()
    root.set("model", "Panda Wave single sphere grasp")
    compiler = root.find("compiler")
    mesh_dir = MODEL_XML.parent / compiler.attrib.pop("meshdir", "")
    for mesh in root.findall("./asset/mesh[@file]"):
        asset = (mesh_dir / mesh.get("file")).resolve(strict=True)
        mesh.set("file", os.path.relpath(asset, path.parent))
    sensors = ET.SubElement(root, "sensor")
    for tip in builder.tips.values():
        body = root.find(f".//body[@name='{tip.body}']")
        ET.SubElement(body, "site", name=tip.zone, type="capsule", pos=fmt(tip.center),
                      quat=fmt(tip.quat), size=fmt(tip.size+SITE_PAD), group="4", rgba="0 0 0 0")
        ET.SubElement(sensors, "touch", name=tip.sensor, site=tip.zone)

    center = plan["center"].copy()
    top = center[2] - RADIUS
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="grasp_table", type="box", size=".103 .103 .014",
                  pos=fmt([*center[:2], top-.014]), friction="1 .008 .0004",
                  solref=".006 1", rgba=".33 .39 .46 1")
    center[2] += .00003
    fruit = ET.SubElement(world, "body", name="test_fruit", pos=fmt(center))
    ET.SubElement(fruit, "freejoint", name="fruit_free")
    # These friction/solver values are simulation assumptions, shared by both controllers.
    ET.SubElement(fruit, "geom", name="fruit_collision", type="sphere", size=str(RADIUS), mass=str(mass),
                  friction=f"{friction} .006 .0004", solref=fmt(FRUIT_SOLREF), solimp=".95 .99 .001",
                  priority="1", rgba=".80 .16 .10 1")
    key = root.find("./keyframe/key[@name='home']")
    home = np.r_[plan["up"], np.zeros(22)]
    key.set("ctrl", fmt(home))
    key.set("qpos", fmt(np.r_[home, center, 1, 0, 0, 0]))
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    fruit_id = model.body("test_fruit").id
    if (model.nu, model.njnt, model.nq, model.nv, model.nsensor, model.neq) != (29, 30, 36, 35, 5, 0):
        raise RuntimeError("Unexpected actuators, sensors or constraints in grasp scene")
    if (not np.array_equal(model.actuator_trnid[:, 0], np.arange(29))
            or not np.array_equal(model.jnt_qposadr, np.arange(30))
            or not np.array_equal(model.jnt_dofadr, np.arange(30))
            or model.joint("fruit_free").type[0] != mujoco.mjtJoint.mjJNT_FREE):
        raise RuntimeError("Unexpected actuator order or fruit joint topology")
    np.testing.assert_allclose(model.body_inertia[fruit_id], .4 * mass * RADIUS**2)
    if model.body_mass[fruit_id] != mass or model.opt.gravity[2] >= -9:
        raise RuntimeError("Incorrect free sphere mass or gravity")
    return model, top


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    else:
        path.unlink(missing_ok=True)


def vector(row, name, values, axes):
    row.update({f"{name}_{k}": float(v) for k, v in zip(axes, values, strict=True)})


class Trial:
    def __init__(self, builder, plan, name, mass, friction, speed):
        self.plan, self.mass, self.speed, self.name = plan, mass, speed, name
        self.folder = OUT / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model, self.top = build(self.folder / "grasp.xml", plan, builder, mass, friction)
        m = self.model
        self.data = home_data(m)
        self.fruit = m.body("test_fruit").id
        self.ball = m.geom("fruit_collision").id
        self.table = m.geom("grasp_table").id
        self.wrist = m.site("wave_wrist_site").id
        self.pad_ids = [m.geom(tip.collider).id for tip in builder.tips.values()]
        self.sensor_ids = [m.sensor(tip.sensor).adr[0] for tip in builder.tips.values()]
        self.pad_index = {geom: i for i, geom in enumerate(self.pad_ids)}
        self.hand = np.array([m.body(int(b)).name.startswith("wave_") for b in m.geom_bodyid])
        self.normal = np.zeros(5)
        self.filtered = np.zeros(5)
        self.progress = APPROACH_PROGRESS.copy()
        self.latch = np.full(5, np.inf)
        self.first = np.full(5, np.inf)
        self.trace, self.contacts, self.frames = [], [], []
        self.phases = {}
        self.dt = m.opt.timestep
        self.lo = np.maximum(m.jnt_range[:29, 0], m.actuator_ctrlrange[:, 0])
        self.hi = np.minimum(m.jnt_range[:29, 1], m.actuator_ctrlrange[:, 1])
        if self.data.ncon or self.height() < 0:
            raise RuntimeError("Sphere or hand has contact at initialization")
        self.sample("initial")

    def label(self, g):
        return self.model.geom(g).name or f"{self.model.body(int(self.model.geom_bodyid[g])).name}@{g}"

    def height(self):
        return self.data.xpos[self.fruit, 2] - RADIUS - self.top

    def sample(self, phase):
        m, d = self.model, self.data
        self.normal.fill(0)
        tangent = np.zeros(5)
        outward = np.zeros((5, 3))
        table_n = nonpad_n = self_n = hand_table_n = hand_up = depth = 0.
        force_buffer = np.zeros(6)
        for i, c in enumerate(d.contact):
            a, b = (int(g) for g in c.geom)
            if not (self.ball in (a, b) or self.hand[a] or self.hand[b]):
                continue
            mujoco.mj_contactForce(m, d, i, force_buffer)
            n = float(force_buffer[0])
            depth = max(depth, -float(c.dist))
            # The contact frame points from geom1 to geom2, force acts on geom2.
            force_world = c.frame.reshape(3, 3).T @ force_buffer[:3]
            other = b if a == self.ball else a
            pad = self.pad_index.get(other) if self.ball in (a, b) else None
            if self.ball in (a, b):
                ball_force = -force_world if a == self.ball else force_world
                if other == self.table:
                    table_n += n
                elif self.hand[other]:
                    hand_up += ball_force[2]
                    if pad is None:
                        nonpad_n += n
                    else:
                        self.normal[pad] += n
                        tangent[pad] += np.linalg.norm(force_buffer[1:3])
                        direction = c.pos - d.xpos[self.fruit]
                        outward[pad] += n * direction/max(np.linalg.norm(direction), 1e-12)
            elif self.hand[a] and self.hand[b]:
                self_n += n
            elif self.table in (a, b):
                hand_table_n += n
            contact = dict(time_s=d.time, phase=phase, geom_a=self.label(a), geom_b=self.label(b),
                           normal_n=n, tangent1_n=force_buffer[1], tangent2_n=force_buffer[2],
                           signed_gap_m=c.dist)
            vector(contact, "point_m", c.pos, "xyz")
            vector(contact, "normal_world", c.frame[:3], "xyz")
            self.contacts.append(contact)
        R = d.site_xmat[self.wrist].reshape(3, 3)
        palm = d.site_xpos[self.wrist]
        fruit = d.xpos[self.fruit]
        rel = R.T @ (fruit - palm)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.fruit, vel, 0)
        opposing = float(np.min([
            outward[0] @ outward[i] / (np.linalg.norm(outward[0])*np.linalg.norm(outward[i]))
            for i in range(1, 5) if self.normal[0]>.02 and self.normal[i]>.02
        ], initial=1.))
        row = dict(time_s=float(d.time), phase=phase, ball_clearance_mm=self.height()*1000,
                   contact_count=d.ncon, ball_table_normal_n=table_n, ball_nonpad_normal_n=nonpad_n,
                   hand_self_normal_n=self_n, hand_table_normal_n=hand_table_n,
                   hand_vertical_support_n=float(hand_up), opposing_pad_cosine=opposing,
                   tip_count=int(np.count_nonzero(self.normal>.02)), max_penetration_mm=depth*1000,
                   sphere_speed_m_s=float(np.linalg.norm(vel[3:])))
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        vector(row, "wrist_m", palm, "xyz")
        vector(row, "wrist_quat", quat, "wxyz")
        vector(row, "ball_m", fruit, "xyz")
        vector(row, "ball_quat", d.xquat[self.fruit], "wxyz")
        vector(row, "ball_rel_wrist_m", rel, "xyz")
        vector(row, "ball_v_m_s", vel[3:], "xyz")
        vector(row, "ball_omega_rad_s", vel[:3], "xyz")
        for i, digit in enumerate(DIGITS):
            row[f"touch_{digit}_n"] = float(d.sensordata[self.sensor_ids[i]])
            row[f"ball_normal_{digit}_n"] = float(self.normal[i])
            row[f"ball_tangent_norm_sum_{digit}_n"] = float(tangent[i])
        for i in range(29):
            row[f"qpos_{m.joint(i).name}_rad"] = float(d.qpos[i])
            row[f"qvel_{m.joint(i).name}_rad_s"] = float(d.qvel[i])
            row[f"ctrl_{m.actuator(i).name}_rad"] = float(d.ctrl[i])
        self.trace.append(row)
        self.frames.append(d.qpos.copy())
        self.first[(self.normal >= .02) & ~np.isfinite(self.first)] = d.time
        if not all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.sensordata, d.actuator_force)):
            raise RuntimeError("Nonfinite simulation state")
        if (np.any(d.warning.number) or np.any(d.qpos[:29] < self.lo-.003)
                or np.any(d.qpos[:29] > self.hi+.003)
                or np.any(d.actuator_force < m.actuator_forcerange[:, 0]-1e-8)
                or np.any(d.actuator_force > m.actuator_forcerange[:, 1]+1e-8)):
            raise RuntimeError("Simulation warning or unacceptable joint/actuator limit excursion")
        if depth > .0015 or hand_table_n > 4 or self_n > 5:
            raise RuntimeError(f"Unexpected collision at {phase}, penetration {depth*1000:.3f} mm, "
                               f"hand/table {hand_table_n:.3f} N, self-contact {self_n:.3f} N")
        self.check_workspace(fruit, phase)

    def check_workspace(self, fruit, phase):
        if float(np.linalg.norm(fruit[:2] - self.plan["center"][:2])) > .065 or self.height() < -.004:
            raise RuntimeError(f"Sphere rolled out of the workspace or fell at {phase}")

    def step(self, phase, target):
        d, m = self.data, self.model
        d.ctrl[:] = np.clip(target, self.lo+2e-6, self.hi-2e-6)
        mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.sample(phase)

    def segment(self, phase, end, time, feedback=False):
        start = self.data.ctrl.copy()
        count = round(time / self.dt)
        self.phases[phase] = [len(self.trace), None]
        for i in range(1, count+1):
            target = start + smooth(i/count)*(end-start)
            if feedback:
                target[7:] = self.hand_control()
            self.step(phase, target)
        self.phases[phase][1] = len(self.trace)
        print(f"{self.name} {phase}: z={self.height()*1000:.2f} mm; "
              f"tip force={np.round(self.normal, 3).tolist()}", flush=True)

    def hand_control(self):
        m, d = self.model, self.data
        self.filtered += self.dt / (.035 + self.dt) * (self.normal-self.filtered)
        for i, gid in enumerate(self.pad_ids):
            force = self.filtered[i]
            gap = mujoco.mj_geomDistance(m, d, gid, self.ball, .10, None)
            if self.normal[i] >= TRIGGER and not np.isfinite(self.latch[i]):
                self.latch[i] = d.time
            if self.name == "baseline":
                rate = 0.
                if not np.isfinite(self.latch[i]):
                    rate = .027 if np.isfinite(self.first[i]) else (.078 if gap < .007 else .31)
                if np.isfinite(self.latch[i]) and self.normal[i] > TRIGGER+.05:
                    rate = -.05
            elif force < .04:
                rate = .18 if gap > .007 else .056
            elif self.name == "ramped":
                age = max(0., d.time - self.first[i])
                fraction = smooth(min(age / LOAD_RAMP_S, 1.))
                preload = TRIGGER + fraction * (SUPPORT_TARGETS[i] - TRIGGER)
                close_rate = .030 + .026 * fraction
                rate = np.clip((preload - force) * .15, -.12, close_rate)
            else:
                # Maintain a simulated support preload after contact, weighted by digit.
                rate = np.clip((SUPPORT_TARGETS[i]-force)*.15, -.12, .09)
            self.progress[i] = np.clip(self.progress[i]+rate*self.speed*self.dt, -.30, .24)
        return self.plan["qf"] + self.progress @ self.plan["dirs"]

    def execute(self):
        p = self.plan
        phase = self.segment
        phase("open", np.r_[p["up"], np.zeros(22)], 2.)
        if abs(self.trace[-1]["ball_table_normal_n"]-self.mass*9.81) > .06 or self.trace[-1]["sphere_speed_m_s"] > .002:
            raise RuntimeError("Sphere did not start in stable equilibrium on table")
        open_grasp = p["qf"] + APPROACH_PROGRESS @ p["dirs"]
        phase("preshape", np.r_[p["up"], open_grasp], 1.25)
        phase("approach", np.r_[p["arm"], open_grasp], 2.5)
        for name, arm, time in (("closing", "arm", 4.3), ("lift", "lift", 2.),
                                ("hold", "lift", 2.2), ("lower", "arm", 2.25)):
            phase(name, np.r_[p[arm], open_grasp], time, feedback=True)
        # Keep the hand at table height during unloading, then raise it before fully opening.
        phase("place_settle", self.data.ctrl.copy(), .40)
        release_grasp = p["qf"] + RELEASE_PROGRESS @ p["dirs"]
        phase("release", np.r_[p["arm"], release_grasp], 1.6)
        phase("retreat", np.r_[p["up"], release_grasp], 1.6)
        phase("released_open", np.r_[p["up"], np.zeros(22)], 1.4)

    def summary(self, error, mass, friction, speed):
        def values(rows, key):
            return np.array([r[key] for r in rows])

        hold = [r for r in self.trace if r["phase"] == "hold"]
        after = self.trace[-1]
        pos = [[r[f"ball_rel_wrist_m_{axis}"] for axis in "xyz"] for r in hold]
        slip = float(np.max(np.linalg.norm(np.subtract(pos, pos[0]), axis=1))*1000) if pos else None
        max_height = float(max(r["ball_clearance_mm"] for r in self.trace))
        if hold:
            hold_min = float(min(values(hold, "ball_clearance_mm")))
            hold_tips = int(min(values(hold, "tip_count")))
            support_min = float(min(values(hold, "hand_vertical_support_n")))
            held = bool(len(hold)*self.dt >= 2.0 and hold_min>=45 and slip<8 and hold_tips==5
                        and max(values(hold,"ball_table_normal_n"))<.03
                        and max(values(hold,"ball_nonpad_normal_n"))<.02
                        and max(values(hold,"opposing_pad_cosine"))<-.20
                        and support_min > mass*9.81*.8)
        else:
            hold_min, hold_tips, support_min, held = None, 0, None, False
        placed = bool(after["phase"]=="released_open" and abs(after["ball_clearance_mm"])<1.5
                      and abs(after["ball_table_normal_n"]-mass*9.81)<.12
                      and after["sphere_speed_m_s"]<.008 and after["tip_count"]==0)
        peak = {digit: float(max(values(self.trace, f"ball_normal_{digit}_n"))) for digit in DIGITS}
        all_contact = [r["time_s"] for r in self.trace if r["tip_count"] == 5]
        first = {}
        trigger_crossing = {}
        early_peak = {}
        touch_difference = {}
        t = values(self.trace, "time_s")
        for digit, first_time in zip(DIGITS, self.first, strict=True):
            first[digit] = float(first_time) if np.isfinite(first_time) else None
            normal = values(self.trace, f"ball_normal_{digit}_n")
            trigger_crossing[digit] = next(iter(t[normal >= TRIGGER]), None)
            crossing = trigger_crossing[digit]
            early_peak[digit] = (float(np.max(normal[(t >= crossing) & (t <= crossing+.100)]))
                                 if crossing is not None else None)
            touch_difference[digit] = float(np.max(np.abs(values(self.trace, f"touch_{digit}_n")-normal)))
        return dict(status="passed" if held and placed and not error else "failed", error=error,
                    last_phase=after["phase"], mass_kg=mass, friction=friction,
                    finger_command_rate_multiplier=speed, contact_solref=FRUIT_SOLREF,
                    steps=len(self.trace)-1, force_trigger_n=TRIGGER, peak_tip_force_n=peak,
                    peak_over_trigger_n={f: max(0., n-TRIGGER) for f,n in peak.items()},
                    first_trigger_s=trigger_crossing, peak_100ms_after_trigger_n=early_peak,
                    first_tip_contact_s=first, first_all_fingers_s=min(all_contact,default=None),
                    max_height_mm=max_height, hold_min_height_mm=hold_min, hold_s=len(hold)*self.dt,
                    min_touching_fingers_during_hold=hold_tips, hold_min_vertical_support_n=support_min,
                    hold_slip_mm=slip, held=held, placed=placed,
                    max_penetration_mm=max(r["max_penetration_mm"] for r in self.trace),
                    max_hand_self_normal_n=max(values(self.trace, "hand_self_normal_n")),
                    max_hand_table_normal_n=max(values(self.trace, "hand_table_normal_n")),
                    max_ball_nonpad_normal_n=max(values(self.trace, "ball_nonpad_normal_n")),
                    max_touch_difference_n=touch_difference,
                    final_ball_speed_mm_s=1000*after["sphere_speed_m_s"],
                    final_ball_table_normal_n=after["ball_table_normal_n"],
                    final_xy_offset_mm=1000*float(np.linalg.norm(
                        self.plan["center"][:2]-[after["ball_m_x"], after["ball_m_y"]])),
                    final_ball_position_m=[after[f"ball_m_{a}"] for a in "xyz"])


def visualize(trial, summary, ffmpeg=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = trial.trace
    t = np.array([r["time_s"] for r in rows])
    plot, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for digit in DIGITS:
        axes[0].plot(t, [r[f"ball_normal_{digit}_n"] for r in rows], label=digit.title())
    label = "Baseline stop trigger" if trial.name == "baseline" else "Baseline reference"
    axes[0].axhline(TRIGGER, linestyle=":", color="#555", label=label)
    axes[0].set_ylabel("Pad normal (N)")
    axes[0].legend(ncols=3, fontsize=8)
    axes[1].plot(t, [r["ball_clearance_mm"] for r in rows], color="#17548b")
    axes[1].set_ylabel("Above table (mm)")
    rel = np.array([[r[f"ball_rel_wrist_m_{a}"] for a in "xyz"] for r in rows])
    ref = trial.phases.get("lift", [0])[0]
    axes[2].plot(t, np.linalg.norm(rel-rel[min(ref,len(rel)-1)],axis=1)*1000, color="#6d3b87")
    axes[2].set(xlabel="Simulation time (s)",ylabel="Relative motion (mm)")
    for phase, color in (("closing","#f6d7ad"),("lift","#cfe8ff"),("hold","#d3f3d8"),
                         ("lower","#cfe8ff"),("release","#ffe1e1")):
        if phase in trial.phases:
            a,b = trial.phases[phase]
            for ax in axes:
                ax.axvspan(t[min(a,len(t)-1)], t[b-1 if b else -1], color=color, alpha=.55)
            axes[1].text((t[min(a,len(t)-1)]+t[b-1 if b else -1])/2, .95, phase.title(),
                         transform=axes[1].get_xaxis_transform(), ha="center", va="top", fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    plot.suptitle(f"Single sphere — {trial.name}")
    plot.savefig(trial.folder / "grasp_curves.png", dpi=150)
    plt.close(plot)

    m = trial.model
    d = home_data(m)
    camera = orbit_camera(m, trial.plan["center"] + [0, 0, .065], [1.15,-1.45,.75], .52)
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    stages = {phase: end-1 for phase,(start,end) in trial.phases.items()
              if end and phase in ("approach","closing","lift","hold","place_settle","release","released_open")}
    first = next((i for i,r in enumerate(rows) if r["tip_count"]), None)
    if first is not None:
        stages["first_contact"] = first
    if summary["status"]!="passed":
        end = trial.phases.get("lift", [None, None])[1]
        stages["failure"] = (end-1 if end and not summary["held"] and not summary["error"]
                             else len(rows)-1)

    def image_at(renderer, i):
        d.qpos[:] = trial.frames[i]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=camera, scene_option=options)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return renderer.render()

    with mujoco.Renderer(m,width=960,height=720) as renderer:
        for phase, i in stages.items():
            Image.fromarray(image_at(renderer,i)).save(trial.folder/f"{phase}.png")
    if ffmpeg:
        video = trial.folder/"grasp.mp4"
        temporary = video.with_suffix(".tmp.mp4")
        try:
            with mujoco.Renderer(m,width=640,height=480) as renderer:
                command = [ffmpeg,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                           "-s","640x480","-r","25","-i","-","-an","-c:v","libx264","-pix_fmt",
                           "yuv420p","-movflags","+faststart",str(temporary)]
                with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
                    for i in range(0,len(rows),20):
                        proc.stdin.write(image_at(renderer,i).tobytes())
                    proc.stdin.close()
                    if proc.wait():
                        raise RuntimeError("FFmpeg failed")
            temporary.replace(video)
            summary["video"] = str(video)
        except (OSError, RuntimeError) as error:
            summary["video_error"] = str(error)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", help="Optional FFmpeg executable")
    parser.add_argument("--case", choices=[r[0] for r in REGIMES], help="Run just one case")
    args = parser.parse_args()
    builder = SceneBuilder()
    raw = json.loads((HERE/"grasp_plan.json").read_text())
    plan = {k: np.asarray(raw[k]) for k in ("arm","up","lift","center","qf","dirs")}
    summaries = {}
    report = OUT / (f"{args.case}_report.json" if args.case else "comparison_report.json")
    report.unlink(missing_ok=True)
    for name,mass,friction,speed in REGIMES:
        if args.case and name!=args.case:
            continue
        trial = Trial(builder, plan, name, mass, friction, speed)
        error = None
        try:
            trial.execute()
        except RuntimeError as exc:
            error = str(exc)
            print(f"{name}: {error}",flush=True)
        summary = trial.summary(error,mass,friction,speed)
        write_rows(trial.folder/"samples.csv", trial.trace)
        write_rows(trial.folder/"contacts.csv", trial.contacts)
        case_report = trial.folder/"report.json"
        case_report.write_text(json.dumps(summary,indent=2)+"\n")
        try:
            visualize(trial,summary,args.ffmpeg if name=="adaptive" else None)
        except (OSError, RuntimeError, ValueError) as exc:
            summary["render_error"] = str(exc)
        case_report.write_text(json.dumps(summary,indent=2)+"\n")
        summaries[name] = summary
        print(json.dumps(summary),flush=True)
        report.write_text(json.dumps(summaries,indent=2)+"\n")
        if name=="adaptive" and (summary["status"]!="passed" or "render_error" in summary):
            return 1
        if args.case:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
