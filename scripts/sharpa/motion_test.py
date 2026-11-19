"""Validate and render position control on the existing Panda–Wave XML."""

import argparse
import csv
import json
import shutil
import subprocess

from render_utils import Image, OUTPUT, mujoco, np, wrist_view
from build_panda_sharpa import MODEL_XML, PREFIX, assert_dimensions, home_data


OUT = OUTPUT / "motion_test"
WAVE = PREFIX + "left_"
FINGER_AXES = ("MCP_FE", "MCP_AA", "PIP", "DIP")
THUMB_AXES = ("CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP")
FIST = {
    "thumb": (.780, .030, .480, .020, .550),
    "index": (.980, -.040, 1.250, .760),
    "middle": (1.030, 0, 1.300, .800),
    "ring": (1.100, .012, 1.350, .850),
    "pinky": (1.160, .052, 1.360, .880),
}
SINGLE = {
    "index": (.740, -.030, 1.000, .530),
    "middle": (.800, 0, 1.070, .580),
    "ring": (.840, .018, 1.120, .610),
    "pinky": (.880, .045, 1.180, .650),
}
# Positive clearance between the official thumb and index collision pads.
PINCH_THUMB = (1.230, .233, .099, -.007, .089)
PINCH_INDEX = (.670, .092, .833, .174)
RAMP_STEPS, HOLD_STEPS, HOME_STEPS = 650, 350, 800
FPS = 25
VISUAL_LIMIT_M = .0008


def inventory(model):
    assert_dimensions(model)
    joint_ids = model.actuator_trnid[:, 0]
    if (len(set(joint_ids)) != model.njnt
            or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
            or not np.all(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.jnt_limited & model.actuator_ctrllimited)
            or not np.all(model.actuator_forcelimited)
            or not np.allclose(model.actuator_gear, [1, 0, 0, 0, 0, 0])):
        raise ValueError("Expected one limited position actuator per hinge")
    if (not np.all(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE)
            or not np.allclose(model.actuator_gainprm[:, 0], -model.actuator_biasprm[:, 1])):
        raise ValueError("The combined model does not use the expected position servos")
    rows = []
    groups = {"arm": [], "hand": []}
    for actuator, jid in enumerate(joint_ids):
        a, j = model.actuator(actuator), model.joint(int(jid))
        group = "hand" if j.name.startswith(WAVE) else "arm"
        groups[group].append(int(j.qposadr[0]))
        rows.append(dict(group=group, joint=j.name, actuator=a.name,
                         joint_min_rad=j.range[0], joint_max_rad=j.range[1],
                         ctrl_min_rad=a.ctrlrange[0], ctrl_max_rad=a.ctrlrange[1],
                         force_min_nm=a.forcerange[0], force_max_nm=a.forcerange[1]))
    if (len(groups["arm"]), len(groups["hand"])) != (7, 22):
        raise ValueError("Expected 7 Panda joints and 22 Wave joints")
    path = OUT / "joint_actuator_ranges.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path.read_text(), end="")
    return np.asarray(groups["arm"]), joint_ids


def pose(model, home, fingers, *, pinky_cmc=None, scale=1.0):
    target = home.copy()
    for finger, angles in fingers.items():
        axes = THUMB_AXES if finger == "thumb" else FINGER_AXES
        for axis, angle in zip(axes, angles, strict=True):
            target[model.actuator(f"{WAVE}{finger}_{axis}").id] = scale * angle
    if pinky_cmc is not None:
        target[model.actuator(WAVE + "pinky_CMC").id] = scale * pinky_cmc
    return target


def local_mount(data):
    flange, wrist = data.site("attachment_site"), data.site(PREFIX + "wrist_site")
    axes = flange.xmat.reshape(3, 3).T
    return np.r_[axes @ (wrist.xpos - flange.xpos), (axes @ wrist.xmat.reshape(3, 3)).ravel()]


class Experiment:
    def __init__(self, model):
        self.model = model
        self.data = home_data(model)
        self.arm, self.joints = inventory(model)
        self.disp_axis = model.jnt_qposadr[self.joints]
        self.arm_home = self.data.qpos[self.arm].copy()
        self.home_ctrl = self.data.ctrl.copy()
        self.mount = local_mount(self.data)
        self.ctrl_lo = np.maximum(model.actuator_ctrlrange[:, 0], model.jnt_range[self.joints, 0])
        self.ctrl_hi = np.minimum(model.actuator_ctrlrange[:, 1], model.jnt_range[self.joints, 1])
        self.state_type = mujoco.mjtState.mjSTATE_INTEGRATION
        self.tip_ids = [model.geom(f"{WAVE}{digit}_fingertip_collision").id for digit in ("thumb", "index")]
        self.active_name = None
        self.results = {}
        self.trace = {}

    def state(self):
        snapshot = np.empty(mujoco.mj_stateSize(self.model, self.state_type))
        mujoco.mj_getState(self.model, self.data, snapshot, self.state_type)
        return snapshot

    def restore(self, snapshot):
        mujoco.mj_setState(self.model, self.data, snapshot, self.state_type)
        mujoco.mj_forward(self.model, self.data)

    def gap_mm(self):
        return float(mujoco.mj_geomDistance(self.model, self.data, *self.tip_ids, 1, None) * 1000)

    def geom_label(self, geom):
        g = self.model.geom(int(geom))
        return g.name or f"{self.model.body(int(g.bodyid[0])).name}@geom{g.id}"

    def move(self, name, end, ramp=RAMP_STEPS, hold=HOLD_STEPS, digits=()):
        self.active_name = name
        m, d = self.model, self.data
        if not np.isfinite(end).all() or np.any((end < self.ctrl_lo) | (end > self.ctrl_hi)):
            raise ValueError(f"{name} has a target outside its official limits")
        start_time, start_ctrl, start_qpos = d.time, d.ctrl.copy(), d.qpos.copy()
        steps = ramp + hold
        states = np.empty((steps, 1 + m.nq + m.nv + 2*m.nu))
        monitored = [m.jnt_qposadr[j] for j in self.joints if m.joint(int(j)).name.startswith(WAVE)
                     and not m.joint(int(j)).name.split("_")[2] in digits]
        peak_depth = peak_speed = idle_motion = arm_drift = 0.0
        contact_steps = 0
        pairs = {}
        for step in range(steps):
            u = min(1., (step + 1) / ramp) if ramp else 1.
            blend = u**3 * (10 + u*(-15 + 6*u))
            d.ctrl[:] = start_ctrl + blend * (end - start_ctrl)
            mujoco.mj_step(m, d)
            states[step] = np.r_[d.time, d.qpos, d.qvel, d.ctrl, d.actuator_force]
            if not np.isfinite(states[step]).all() or np.any(d.warning.number):
                raise RuntimeError(f"{name}: instability at MuJoCo step {step + 1}")
            violation = max(np.max(m.jnt_range[:, 0] - d.qpos), np.max(d.qpos - m.jnt_range[:, 1]))
            if violation > .002 or np.any(d.ctrl < self.ctrl_lo - 1e-10) or np.any(d.ctrl > self.ctrl_hi + 1e-10):
                raise RuntimeError(f"{name}: joint or actuator limit at step {step + 1}")
            if (np.any(d.actuator_force < m.actuator_forcerange[:, 0] - 1e-8)
                    or np.any(d.actuator_force > m.actuator_forcerange[:, 1] + 1e-8)):
                raise RuntimeError(f"{name}: actuator force outside official range at step {step + 1}")
            peak_speed = max(peak_speed, float(np.max(np.abs(d.qvel))))
            arm_drift = max(arm_drift, float(np.max(np.abs(d.qpos[self.arm] - self.arm_home))))
            if monitored:
                idle_motion = max(idle_motion, float(np.max(np.abs(d.qpos[monitored] - start_qpos[monitored]))))
            if np.max(np.abs(local_mount(d) - self.mount)) > 1e-8:
                raise RuntimeError(f"{name}: wrist shifted relative to Panda's flange")
            contact_steps += bool(d.ncon)
            for contact in d.contact:
                pair = " / ".join(sorted(self.geom_label(g) for g in contact.geom))
                depth = max(0., -float(contact.dist))
                pairs[pair] = max(pairs.get(pair, 0.), depth * 1000)
                peak_depth = max(peak_depth, depth)
                bodies = [m.body(int(m.geom_bodyid[g])).name for g in contact.geom]
                if depth > VISUAL_LIMIT_M or (any(b.startswith(PREFIX) for b in bodies)
                                             and not all(b.startswith(PREFIX) for b in bodies)):
                    raise RuntimeError(f"{name}: contact {pair}, depth {depth*1000:.3f} mm, step {step+1}")
        mujoco.mj_forward(m, d)
        tracking = float(np.max(np.abs(d.qpos[self.disp_axis] - end)))
        final_speed = float(np.max(np.abs(d.qvel)))
        if (not np.isclose(d.time - start_time, steps * m.opt.timestep)
                or peak_speed > 5.0 or arm_drift > .025 or final_speed > .04 or tracking > .045
                or idle_motion > .025):
            raise RuntimeError(f"{name}: speed {peak_speed:.3f}, settled {final_speed:.3f}, arm drift "
                               f"{arm_drift:.4f}, tracking {tracking:.4f}, idle motion {idle_motion:.4f}")
        self.trace[name] = states
        self.results[name] = dict(
            status="passed", steps=steps, time_s=steps*m.opt.timestep,
            max_speed_rad_s=peak_speed, final_speed_rad_s=final_speed,
            max_arm_drift_rad=arm_drift, max_idle_finger_drift_rad=idle_motion,
            max_target_error_rad=tracking, contact_steps=contact_steps,
            max_penetration_mm=peak_depth*1000, contacts_mm=pairs,
            thumb_index_clearance_mm=self.gap_mm(),
            hand_target_rad={m.actuator(i).name: float(end[i]) for i in range(m.nu)
                             if m.actuator(i).name.startswith(WAVE)},
        )
        print(f"{name}: {steps} steps, error {tracking:.4f} rad, contacts {contact_steps} steps, "
              f"max penetration {peak_depth*1000:.3f} mm, pad gap {self.gap_mm():.2f} mm")

    def run(self):
        m, d, home = self.model, self.data, self.home_ctrl
        all_fingers = tuple(FIST)
        self.move("01_open", home, ramp=0, hold=HOME_STEPS, digits=all_fingers)
        open_state = self.state()
        self.move("02_half_fist", pose(m, home, FIST, pinky_cmc=.05, scale=.53), digits=all_fingers)
        self.move("03_fist", pose(m, home, FIST, pinky_cmc=.05), digits=all_fingers)
        self.move("04_reopened", home, ramp=750, hold=400, digits=all_fingers)

        for i, (digit, angles) in enumerate(SINGLE.items(), 5):
            self.restore(open_state)
            target = pose(m, home, {digit: angles}, pinky_cmc=.07 if digit == "pinky" else None)
            self.move(f"{i:02}_{digit}_curl", target, digits=(digit,))
            if d.joint(f"{WAVE}{digit}_PIP").qpos[0] < .8:
                raise RuntimeError(f"{digit} did not bend")
        self.restore(open_state)
        self.move("09_thumb_opposition", pose(m, home, {"thumb": PINCH_THUMB}, scale=.82), digits=("thumb",))
        if d.joint(WAVE + "thumb_CMC_FE").qpos[0] < .9:
            raise RuntimeError("Thumb did not oppose")
        self.move("10_thumb_index_pinch", pose(m, home, {"thumb": PINCH_THUMB, "index": PINCH_INDEX}),
                  digits=("thumb", "index"))
        if not -VISUAL_LIMIT_M * 1000 <= self.gap_mm() <= 3:
            raise RuntimeError(f"Thumb/index pad clearance {self.gap_mm():.2f} mm is outside the pinch envelope")

    def save_trace(self):
        if not self.trace:
            return
        m = self.model
        combined = np.concatenate(list(self.trace.values()))
        t, q, v, u, f = np.split(combined, [1, 1+m.nq, 1+m.nq+m.nv, 1+m.nq+m.nv+m.nu], axis=1)
        np.savez_compressed(
            OUT / "motion_trace.npz", time_s=t[:, 0], qpos=q, qvel=v, ctrl=u, actuator_force_nm=f,
            joints=[m.joint(i).name for i in range(m.njnt)],
            actuators=[m.actuator(i).name for i in range(m.nu)],
            stages=list(self.trace),
            stage_offsets=np.r_[0, np.cumsum([len(rows) for rows in self.trace.values()])],
        )


def render_state(model, data, row):
    data.time = row[0]
    data.qpos[:] = row[1:1+model.nq]
    data.qvel[:] = row[1+model.nq:1+model.nq+model.nv]
    data.ctrl[:] = row[-2*model.nu:-model.nu]
    mujoco.mj_forward(model, data)


def encode_video(ffmpeg, model, data, render, trace):
    path = OUT / "open_close.mp4"
    temporary = path.with_suffix(".tmp.mp4")
    frame_stride = round(1 / (FPS * model.opt.timestep))
    if not np.isclose(frame_stride * model.opt.timestep * FPS, 1):
        raise ValueError("Video frame interval must match the physics step")
    frames = np.concatenate([rows for name, rows in trace.items() if name[:2] in ("01", "02", "03", "04")])
    indices = list(range(0, len(frames), frame_stride))
    indices.append(len(frames) - 1)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "640x480", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i in indices:
                render_state(model, data, frames[i])
                encoder.stdin.write(render().tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the verified motion")
        temporary.replace(path)
        return dict(status="passed", file=str(path), fps=FPS, frames=len(indices))
    finally:
        temporary.unlink(missing_ok=True)


def render_results(experiment, ffmpeg):
    m, d = experiment.model, home_data(experiment.model)
    for link in range(7):
        m.geom_group[m.geom_bodyid == m.body(f"link{link}").id] = 5
    options = mujoco.MjvOption()
    options.geomgroup[3:] = 0
    options.sitegroup[:] = 0
    camera = wrist_view(m, d, PREFIX + "wrist_site", (1, -.63, -.12), .38)

    def render(renderer, view):
        renderer.update_scene(d, camera=view, scene_option=options)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return renderer.render()

    with mujoco.Renderer(m, width=960, height=720) as renderer:
        for name, rows in experiment.trace.items():
            render_state(m, d, rows[-1])
            view = camera
            if name == "10_thumb_index_pinch":
                view = wrist_view(m, d, PREFIX + "wrist_site", (1, -.38, .26), .36)
            path = OUT / (name + ".png")
            Image.fromarray(render(renderer, view)).save(path)
            experiment.results[name]["image"] = str(path)
    if not ffmpeg:
        return dict(status="skipped", reason="ffmpeg was not found")
    try:
        with mujoco.Renderer(m, width=640, height=480) as renderer:
            return encode_video(ffmpeg, m, d, lambda: render(renderer, camera), experiment.trace)
    except (OSError, RuntimeError) as error:
        return dict(status="failed", reason=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"), help="Path to an optional FFmpeg encoder")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    experiment = Experiment(mujoco.MjModel.from_xml_path(str(MODEL_XML)))
    report = {
        "model": str(MODEL_XML), "mujoco_version": mujoco.__version__,
        "joint_counts": {"panda": 7, "sharpa": 22, "actuators": 29},
        "actions": experiment.results,
    }
    try:
        experiment.run()
        print("Rendering motion previews", flush=True)
        report["video"] = render_results(experiment, args.ffmpeg)
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", failed_stage=experiment.active_name, error=str(error))
        raise
    finally:
        experiment.save_trace()
        path = OUT / "motion_report.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
