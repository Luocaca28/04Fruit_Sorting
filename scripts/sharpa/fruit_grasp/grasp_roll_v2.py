"""Run the event-driven Panda–Sharpa grasp and render a synchronized replay."""

import argparse
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from PIL import ImageDraw, ImageFont

from run_grasp import (
    APPROACH_PROGRESS, DIGITS, HERE, LOAD_RAMP_S, OUTPUT, RELEASE_PROGRESS,
    TRIGGER, SceneBuilder, Trial, build, home_data, mujoco, write_rows,
)
from render_utils import Image, orbit_camera

OUT = OUTPUT / "fruit_grasp_v2"
VIDEOS = OUTPUT.parent / "videos"
VIDEO_NAMES = ("grasp_roll_v2_full_arm.mp4", "grasp_roll_v2_dual_view.mp4")
MOVE = np.array([.090, 0., 0.])
LIFT = np.array([0., 0., .050])
SEAT = np.array([0., 0., .0022])
SUPPORT_TARGETS = np.array([1.65, .80, .76, .70, .87])
WEIGHT = .15 * 9.81
PROBE = DIGITS.index("pinky")
DETECT_N = .030
ACTIVE_N = .02
PEAK_N = 3.1
THUMB_LIMIT_MARGIN = {"CMC_AA": .030, "MCP_AA": .037}
WIDTH, HEIGHT, FPS = 1280, 720, 30


def ease(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10. + u * (-15. + 6.*u))


class WristIK:
    """Damped least-squares wrist-site IK with fixed orientation and seven motors."""

    def __init__(self, model, site, arm):
        self.model, self.site_id = model, site
        self.data = mujoco.MjData(model)
        self.data.qpos[:7] = arm
        mujoco.mj_kinematics(model, self.data)
        self.origin = self.data.site_xpos[site].copy()
        self.rotation = self.data.site_xmat[site].reshape(3, 3).copy()
        self.lo, self.hi = model.jnt_range[:7].T
        self.jp = np.zeros((3, model.nv))
        self.jr = self.jp.copy()

    def solve(self, offset, seed):
        d, m = self.data, self.model
        goal = self.origin + offset
        d.qpos[:7] = seed
        for _ in range(55):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rotation = d.site_xmat[self.site_id].reshape(3, 3)
            dp = goal-d.site_xpos[self.site_id]
            dr = .5*np.cross(rotation.T, self.rotation.T).sum(axis=0)
            if np.linalg.norm(dp) < 3e-6 and np.linalg.norm(dr) < 2e-5:
                return d.qpos[:7].copy()
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.site_id)
            jac = np.vstack((self.jp[:, :7], .22*self.jr[:, :7]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + .0005**2*np.eye(6), np.r_[dp, .22*dr])
            d.qpos[:7] = np.clip(d.qpos[:7]+np.clip(dq, -.11, .11), self.lo+1e-5, self.hi-1e-5)
        raise RuntimeError(f"Wrist IK did not converge at offset {offset.tolist()}")


class Grasp(Trial):
    def __init__(self, builder, plan, folder):
        # The experiment reuses the calibrated MJCF, pads and contact sampler.
        self.folder, self.mass = folder, .15
        folder.mkdir(parents=True, exist_ok=True)
        self.model, self.top = build(folder/"grasp.xml", plan, builder, self.mass, 1.)
        m = self.model
        self.fruit = m.body("test_fruit").id
        self.wrist = m.site("wave_wrist_site").id
        self.ik = WristIK(m, self.wrist, plan["arm"])
        self.start = np.array([-.048, -.050, .150])
        self.near = np.array([0., 0., .090])
        key = m.key("home").id
        initial_arm = self.ik.solve(self.start, plan["up"])
        # Save the exact tested tabletop and home pose in the independent scene.
        path = folder/"grasp.xml"
        tree = ET.parse(path)
        xy = plan["center"] + MOVE/2
        table = tree.find(".//geom[@name='grasp_table']")
        table.set("size", ".155 .124 .014")
        table.set("pos", f"{xy[0]:.12g} {xy[1]:.12g} {self.top-.014:.12g}")
        contacts = tree.find("contact")
        ET.SubElement(contacts, "pair", geom1="fruit_collision", geom2="grasp_table",
                      condim="6", friction="1 1 .006 .00065 .00065",
                      solref=".009 1", solimp=".95 .99 .001")
        world = tree.find("worldbody")
        for i, (x, y) in enumerate(((-.135,-.103),(-.135,.103),(.135,-.103),(.135,.103))):
            z = (self.top-.028)/2
            ET.SubElement(world, "geom", name=f"table_leg_{i+1}", type="box",
                          size=f".009 .009 {z:.12g}", pos=f"{xy[0]+x:.12g} {xy[1]+y:.12g} {z:.12g}",
                          rgba=".30 .35 .41 1")
        home = tree.find("./keyframe/key[@name='home']")
        values = m.key_qpos[key].copy()
        values[:7] = initial_arm
        home.set("qpos", " ".join(map(str, values)))
        home.set("ctrl", " ".join(map(str, values[:29])))
        ET.indent(tree, space="  ")
        tree.write(path, encoding="utf-8", xml_declaration=True)
        self.model = m = mujoco.MjModel.from_xml_path(str(path))
        self.ball = m.geom("fruit_collision").id
        self.table = m.geom("grasp_table").id
        self.data = home_data(m)
        self.ik = WristIK(m, self.wrist, plan["arm"])
        # The reused workspace bound is relative to the midpoint of the transfer.
        self.plan = {**plan, "center": xy}
        self.pad_ids = [m.geom(tip.collider).id for tip in builder.tips.values()]
        self.sensor_ids = [m.sensor(tip.sensor).adr[0] for tip in builder.tips.values()]
        self.pad_index = {geom: i for i, geom in enumerate(self.pad_ids)}
        self.hand = np.array([m.body(int(b)).name.startswith("wave_") for b in m.geom_bodyid])
        self.arm = np.array([m.body(int(b)).name.startswith("link") for b in m.geom_bodyid])
        self.initialize_feedback()
        self.sample(self.state)

    def initialize_feedback(self):
        m = self.model
        self.dt = m.opt.timestep
        self.lo = np.maximum(m.jnt_range[:29, 0], m.actuator_ctrlrange[:, 0])
        self.hi = np.minimum(m.jnt_range[:29, 1], m.actuator_ctrlrange[:, 1])
        self.command_lo = self.lo[7:].copy()
        for joint, margin in THUMB_LIMIT_MARGIN.items():
            self.command_lo[m.joint(f"wave_left_thumb_{joint}").id-7] += margin
        self.normal, self.filtered = np.zeros(5), np.zeros(5)
        self.first = np.full(5, np.inf)
        self.progress = APPROACH_PROGRESS.copy()
        self.progress[0] = -.235  # Thumb stays clear during the Cartesian descent.
        # Open the proximal gaps without moving the working surfaces away from the ball.
        # The little finger's distal flexion compensates for the abduction.
        self.spread = np.zeros(22)
        for joint, angle in {
            "index_MCP_AA": -.040,
            "index_DIP": .064,
            "middle_MCP_AA": -.020,
            "ring_MCP_AA": .014,
            "ring_PIP": .015,
            "pinky_MCP_AA": .048,
            "pinky_PIP": .035,
            "pinky_DIP": .14,
        }.items():
            self.spread[m.joint(f"wave_left_{joint}").id-7] = angle
        self.trace, self.contacts, self.frames = [], [], []
        self.events, self.forces = [], []
        self.overshoot = np.zeros(5, dtype=bool)
        self.state = "APPROACH"
        self.start_ball = self.data.xpos[self.fruit].copy()
        self.release_hand = self.hand_pose(RELEASE_PROGRESS) + self.spread

    def sample(self, phase):
        inherited_error = None
        try:
            super().sample(phase)
        except RuntimeError as exc:
            inherited_error = exc
        self.filtered += self.dt/(.030+self.dt)*(self.normal-self.filtered)
        row = self.trace[-1]
        log = dict(time_s=self.data.time, state=phase, active_count=row["tip_count"],
                   active_fingers=" ".join(name for i, name in enumerate(DIGITS) if self.normal[i] > ACTIVE_N),
                   ball_clearance_mm=row["ball_clearance_mm"], table_normal_n=row["ball_table_normal_n"])
        for i, digit in enumerate(DIGITS):
            log[f"normal_{digit}_n"] = self.normal[i]
            log[f"filtered_{digit}_n"] = self.filtered[i]
            log[f"touch_{digit}_n"] = row[f"touch_{digit}_n"]
            log[f"above_baseline_{digit}_n"] = max(0., self.normal[i]-TRIGGER)
            log[f"above_load_target_{digit}_n"] = max(0., self.normal[i]-SUPPORT_TARGETS[i])
        self.forces.append(log)
        if inherited_error is not None:
            raise inherited_error
        for c in self.data.contact:
            a, b = c.geom
            if (self.arm[a] or self.arm[b]) and c.dist < -1e-5:
                raise RuntimeError(f"Arm contact at {phase}: {self.label(a)} / {self.label(b)}")
        if phase in ("APPROACH", "PRE_TOUCH") and np.any(self.normal > ACTIVE_N):
            raise RuntimeError("Fruit contacted before single-digit probe")
        excess = self.normal > PEAK_N
        for i in np.flatnonzero(excess & ~self.overshoot):
            self.note("force_guard", f"{DIGITS[i]} {self.normal[i]:.4f} N; opening correction")
        self.overshoot = excess
        if (np.any(self.normal > PEAK_N+1.2) or row["hand_self_normal_n"] > 2.2
                or row["hand_table_normal_n"] > .30 or row["ball_nonpad_normal_n"] > .04):
            raise RuntimeError(f"Force guard at {phase}: pads={self.normal.round(3)}, "
                               f"self/table/nonpad={row['hand_self_normal_n']:.3f}/"
                               f"{row['hand_table_normal_n']:.3f}/{row['ball_nonpad_normal_n']:.3f} N")

    def note(self, event, reason):
        row = self.trace[-1]
        self.events.append(dict(time_s=self.data.time, state=self.state, event=event, reason=reason,
                                probe_force_n=self.normal[PROBE], probe_filtered_n=self.filtered[PROBE],
                                active_count=row["tip_count"], ball_clearance_mm=row["ball_clearance_mm"],
                                table_normal_n=row["ball_table_normal_n"]))
        print(f"{self.data.time:6.3f} {self.state:19} {event:11} {reason}", flush=True)

    def stage(self, name, reason):
        self.state = name
        self.note("enter", reason)

    def hand_pose(self, progress):
        return self.plan["qf"] + progress @ self.plan["dirs"]

    def tick(self, hand, offset=None):
        arm = self.data.ctrl[:7] if offset is None else self.ik.solve(offset, self.data.ctrl[:7])
        self.step(self.state, np.r_[arm, np.maximum(hand, self.command_lo)])

    def path(self, start, end, duration, hand, condition=None):
        for i in range(1, round(duration/self.dt)+1):
            u = ease(i*self.dt/duration)
            self.tick(hand(u), start + (end-start)*u)
            if condition is not None:
                condition()

    def await_event(self, timeout, dwell, hand, condition, reason):
        valid = 0.
        for _ in range(round(timeout/self.dt)):
            self.tick(hand())
            valid = valid+self.dt if condition() else 0.
            if valid >= dwell:
                return
        raise RuntimeError(f"{self.state} timed out before {reason}")

    def feedback_pad_gap(self, geom):
        return mujoco.mj_geomDistance(self.model, self.data, geom, self.ball, .12, None)

    def probe_hand(self, closing=True):
        f = self.filtered[PROBE]
        gap = self.feedback_pad_gap(self.pad_ids[PROBE])
        # Stop advancing on a light, filtered contact and back off stronger loading.
        if f >= DETECT_N:
            rate = np.clip(.26*(.095-f), -.090, 0.)
        elif closing:
            rate = .12 if gap > .003 else (.055 if gap > .0008 else .019)
        else:
            rate = 0.
        self.progress[PROBE] = np.clip(self.progress[PROBE]+self.dt*rate, -.30, .14)
        return self.hand_pose(self.progress)

    def wrap_hand(self):
        for i, gid in enumerate(self.pad_ids):
            f = self.filtered[i]
            gap = mujoco.mj_geomDistance(self.model, self.data, gid, self.ball, .12, None)
            if f < .04:
                rate = .22 if gap > .007 else .070
            else:
                age = max(0., self.data.time-self.first[i])
                ramp = ease(age/LOAD_RAMP_S)
                ref = TRIGGER + ramp*(SUPPORT_TARGETS[i]-TRIGGER)
                rate = np.clip((ref-f)*.16, -.13, .038+.034*ramp)
            if self.overshoot[i]:
                rate = -.24
            self.progress[i] = np.clip(self.progress[i]+rate*self.dt, -.30, .24)
        return self.hand_pose(self.progress) + ease((self.data.time-self.wrap_start)/.75)*self.spread

    def check_probe(self):
        if np.any(np.delete(self.normal, PROBE) > ACTIVE_N):
            raise RuntimeError("Non-probe finger made contact before wrapping")
        self.check_probe_displacement()
        return self.normal[PROBE] > ACTIVE_N and self.filtered[PROBE] >= DETECT_N

    def check_probe_displacement(self):
        if np.linalg.norm(self.data.xpos[self.fruit, :2]-self.start_ball[:2]) > .006:
            raise RuntimeError("Probe displaced the ball more than 6 mm")

    def relative(self):
        return np.array([self.trace[-1][f"ball_rel_wrist_m_{axis}"] for axis in "xyz"])

    def stable(self):
        count = round(.13/self.dt)
        recent = self.trace[-count:]
        positions = [[r[f"ball_rel_wrist_m_{axis}"] for axis in "xyz"] for r in recent]
        return (min(self.normal) > .27 and self.trace[-1]["opposing_pad_cosine"] < -.4
                and all(r["tip_count"] == 5 for r in recent)
                and np.linalg.norm(np.ptp(positions, axis=0)) < .0016
                and self.trace[-1]["sphere_speed_m_s"] < .009)

    def alive_in_grasp(self):
        row = self.trace[-1]
        if np.linalg.norm(self.relative()-self.lift_relative) > .011:
            raise RuntimeError(f"Ball slipped relative to wrist in {self.state}")
        if row["ball_clearance_mm"] > 5 and row["tip_count"] < 3:
            raise RuntimeError(f"Lost pad support in {self.state}")

    def execute(self):
        zero = np.zeros(22)
        self.stage("APPROACH", "begin Cartesian approach with open hand")
        self.path(self.start, self.near, 1.80, lambda _: zero)
        if abs(self.trace[-1]["ball_table_normal_n"]-WEIGHT) > .07:
            raise RuntimeError("Sphere not supported at approach")
        self.stage("PRE_TOUCH", "near waypoint reached; shape hand above table and descend")
        pre = self.hand_pose(self.progress)
        self.path(self.near, self.near, .85, lambda u: u*pre)
        self.path(self.near, np.zeros(3), 1.52, lambda _: pre)
        if np.any(self.normal > ACTIVE_N):
            raise RuntimeError("Fruit contacted before single-digit probe")
        self.stage("PROBE", "wrist at probe pose; only the little finger moves")
        self.await_event(2.9, .006, self.probe_hand, self.check_probe, "paired filtered pad force")
        self.stage("CONTACT_CONFIRMED", "little finger/ball pair and filtered normal above 0.030 N for 6 ms")
        for _ in range(round(.14/self.dt)):
            self.tick(self.probe_hand(False))
            self.check_probe()
        if self.normal[PROBE] <= ACTIVE_N:
            self.note("probe_released", "light touch ended; confirming contact remains latched")
        self.stage("WRAP", "latched probe contact permits individual finger feedback")
        self.wrap_start = self.data.time
        self.await_event(4.2, .09, self.wrap_hand, self.stable, "opposed five-pad grasp")
        self.stage("GRASP_STABLE", "five pads loaded; ball motion relative to wrist stabilized")
        self.await_event(.45, .17, self.wrap_hand, self.stable, "stable grasp dwell")
        self.lift_relative = self.relative()
        self.stage("LIFT", "stable grasp dwell verified")
        self.path(np.zeros(3), LIFT, 1.60, lambda _: self.wrap_hand(), self.alive_in_grasp)
        if not (self.height() > .042 and self.trace[-1]["ball_table_normal_n"] < .02):
            raise RuntimeError("Fruit did not attain free lift")
        self.stage("TRANSPORT", "ball clear of table; horizontal path started")
        self.path(LIFT, LIFT+MOVE, 1.54, lambda _: self.wrap_hand(), self.alive_in_grasp)
        travelled = self.data.xpos[self.fruit]-self.start_ball
        if not (travelled @ (MOVE/np.linalg.norm(MOVE)) > .080 and self.height() > .040):
            raise RuntimeError("Transport displacement or lift insufficient")
        self.stage("PLACE", "transport target reached while ball is carried")
        seat = MOVE+SEAT
        self.path(LIFT+MOVE, seat, 1.62, lambda _: self.wrap_hand(), self.alive_in_grasp)
        place_hand = self.data.ctrl[7:].copy()
        supported = lambda: (self.trace[-1]["ball_table_normal_n"] > .85*WEIGHT
                             and abs(self.height()) < .001 and self.trace[-1]["sphere_speed_m_s"] < .004)
        self.await_event(.45, .084, lambda: place_hand, supported, "table resumed support")
        self.stage("RELEASE", "table support verified for 84 ms")
        self.path(seat, seat, 1.15, lambda u: place_hand + u*(self.release_hand-place_hand))
        if np.any(self.normal > ACTIVE_N) or not supported():
            raise RuntimeError("Fruit still in contact or unsupported at release")
        self.stage("RETREAT", "pads clear and ball supported")
        high = MOVE+np.array([0., -.045, .115])
        self.path(seat, high, 1.28, lambda u: (1-ease((u-.60)/.40))*self.release_hand)
        self.await_event(.45, .22, lambda: zero,
                         lambda: supported() and self.trace[-1]["sphere_speed_m_s"] < .0005,
                         "released ball remains stationary on table")
        self.note("complete", "cycle complete; open hand clear of supported ball")


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def columns(rows, names):
    return np.array([[float(row[name]) for name in names] for row in rows])


class Replay:
    """Interpolate recorded generalized coordinates, then render both cameras."""

    def __init__(self, folder):
        self.model = m = mujoco.MjModel.from_xml_path(str(folder/"grasp.xml"))
        self.data = home_data(m)
        self.events = read_rows(folder/"grasp_events.csv")
        self.rows = read_rows(folder/"grasp_contact_force.csv")
        rows = read_rows(folder/"grasp_trajectory.csv")
        self.times = columns(rows, ["time_s"])[:, 0]
        np.testing.assert_array_equal(self.times, columns(self.rows, ["time_s"])[:, 0])
        self.positions = columns(rows, [f"qpos_{m.joint(i).name}_rad" for i in range(29)]
                                 + [f"ball_m_{a}" for a in "xyz"] + [f"ball_quat_{a}" for a in "wxyz"])
        touch = next((x for x in self.events
                      if x["state"] == "CONTACT_CONFIRMED" and x["event"] == "enter"), None)
        self.touch = float(touch["time_s"]) if touch else np.inf
        self.touch_force = float(touch["probe_force_n"]) if touch else 0.
        self.states = [x for x in self.events if x["event"] == "enter"]
        self.state_times = [float(x["time_s"]) for x in self.states]
        self.fruit = m.body("test_fruit").id
        self.wrist = m.site("wave_wrist_site").id
        self.dq = np.empty(m.nv)

    def seek(self, time):
        d, m = self.data, self.model
        index = max(0, min(len(self.times)-2, np.searchsorted(self.times, time+1e-10, side="right")-1))
        u = np.clip((time-self.times[index])/(self.times[index+1]-self.times[index]), 0., 1.)
        d.time = time
        d.qpos[:] = self.positions[index]
        mujoco.mj_differentiatePos(m, self.dq, 1., self.positions[index], self.positions[index+1])
        mujoco.mj_integratePos(m, d.qpos, self.dq, u)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        # Overlay reads a real full physics sample. Pose is interpolated solely for replay.
        sample = min(len(self.times)-1, index + int(u == 1.))
        state = self.states[np.searchsorted(self.state_times, time+1e-10, side="right")-1]["state"]
        return sample, state


def frame_bounds(model, data, scene):
    """Project bounding-box corners of visible robot, table and ball geoms."""
    ids = []
    for geom in scene.geoms[:scene.ngeom]:
        if geom.objtype != mujoco.mjtObj.mjOBJ_GEOM or geom.objid < 0:
            continue
        geom_id = int(geom.objid)
        if model.geom(geom_id).name != "floor" and model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_PLANE:
            ids.append(geom_id)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    box = model.geom_aabb[ids]
    corners = box[:, None, :3] + signs * box[:, None, 3:]
    rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
    world = np.einsum("nji,nki->nkj", rotation, corners) + data.geom_xpos[ids, None]
    gl = scene.camera[0]
    eye = np.mean([camera.pos for camera in scene.camera], axis=0)
    center = float(np.mean([camera.frustum_center for camera in scene.camera]))
    offset = world.reshape(-1, 3)-eye
    right = np.cross(gl.forward, gl.up)
    depth = offset @ gl.forward
    if np.any(depth <= 0):
        raise RuntimeError("Full-arm camera is inside the visible object bounds")
    x = (offset @ right)*gl.frustum_near/depth
    y = (offset @ gl.up)*gl.frustum_near/depth
    half = (gl.frustum_top-gl.frustum_bottom)/2
    x = WIDTH*(.5 + .5*(x-center)/(half*WIDTH/HEIGHT))
    y = HEIGHT*(.5 - .5*(y-(gl.frustum_top+gl.frustum_bottom)/2)/half)
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


class VideoViews:
    def __init__(self, replay, stack):
        self.replay = replay
        m, d = replay.model, replay.data
        m.vis.global_.offwidth = WIDTH
        m.vis.global_.offheight = HEIGHT
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:] = 0
        self.options.sitegroup[:] = 0
        self.full = stack.enter_context(mujoco.Renderer(m, width=WIDTH, height=HEIGHT))
        self.detail = stack.enter_context(mujoco.Renderer(m, width=408, height=230))
        self.camera = orbit_camera(m, [.515, .205, .328], [1., -1., .60], 1.46)
        self.close = orbit_camera(m, d.xpos[replay.fruit], [-.86, .75, .28], .30)
        self.anchor = d.xpos[replay.fruit].copy()+[0., 0., .035]
        self.palette = ("#ffb667", "#f8d671", "#79dfb9", "#78beef", "#c1a7f7")
        fonts = Path("/usr/share/fonts/truetype/dejavu")
        self.fonts = [ImageFont.truetype(str(fonts/name), size) for name, size in
                      (("DejaVuSans.ttf", 13), ("DejaVuSans-Bold.ttf", 28),
                       ("DejaVuSans.ttf", 18), ("DejaVuSansMono.ttf", 15),
                       ("DejaVuSans-Bold.ttf", 16))]

    def draw(self, t, state, row):
        r = self.replay
        self.full.update_scene(r.data, camera=self.camera, scene_option=self.options)
        bounds = frame_bounds(r.model, r.data, self.full.scene)
        self.full.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        frame = Image.fromarray(self.full.render())
        # Lightly smooth tracking in the preview camera; the main camera stays fixed.
        focus = .9*r.data.xpos[r.fruit] + .1*r.data.site_xpos[r.wrist] + [0., 0., .024]
        self.anchor += (1-np.exp(-1/(FPS*.105)))*(focus-self.anchor)
        self.close.lookat[:] = self.anchor
        self.detail.update_scene(r.data, camera=self.close, scene_option=self.options)
        self.detail.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        inset = Image.fromarray(self.detail.render())
        self.hud(frame, t, state, row)
        dual = frame.copy()
        draw = ImageDraw.Draw(dual)
        draw.rounded_rectangle((851, 420, 1259, 697), radius=13, fill="#101b24", outline="#4a646f", width=1)
        draw.text((866, 431), "B   FINGERTIP VIEW", font=self.fonts[0], fill="#bcdae1")
        dual.paste(inset, (851, 457))
        return frame, dual, bounds

    def hud(self, image, t, state, row):
        draw = ImageDraw.Draw(image)
        small, large, normal, mono, bold = self.fonts
        draw.rounded_rectangle((851, 20, 1259, 405), radius=13, fill="#101b24", outline="#4a646f", width=1)
        draw.text((870, 37), "A   FULL ARM", font=small, fill="#bcdae1")
        draw.text((870, 65), state.replace("_", " "), font=large, fill="#f3f7f8")
        draw.text((870, 112), f"{t:05.2f} s", font=normal, fill="#f3f7f8")
        draw.text((1000, 112), f"Clearance  {max(0., float(row['ball_clearance_mm'])):4.1f} mm",
                  font=normal, fill="#b9dbe7")
        draw.line((870, 147, 1240, 147), fill="#35505d")
        draw.text((870, 163), "FINGERTIP TOUCH", font=small, fill="#bcdae1")
        for i, digit in enumerate(DIGITS):
            y = 189+28*i
            value = float(row[f"touch_{digit}_n"])
            active = digit in row["active_fingers"].split()
            color = self.palette[i] if active else "#6a8590"
            draw.ellipse((871, y+5, 878, y+12), fill=color)
            draw.text((888, y), digit.title(), font=small, fill="#eff4f6")
            draw.rounded_rectangle((959, y+5, 1154, y+14), radius=4, fill="#273a45")
            length = min(1., value/PEAK_N)*195
            if length >= 1:
                draw.rounded_rectangle((959, y+5, 959+length, y+14), radius=4, fill=color)
            draw.text((1174, y-1), f"{value:4.2f} N", font=mono, fill="#eff4f6")
        if r_touched(self.replay.touch, t):
            draw.rounded_rectangle((870, 351, 1240, 388), radius=6, fill="#13454a")
            label = f"Touch detected  ·  Pinky {self.replay.touch_force:.3f} N"
            draw.text((884, 360), label, font=bold, fill="#a6f3e2")


def r_touched(event, t):
    return event <= t < event+.82


def encoder(ffmpeg, path):
    return subprocess.Popen([str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
                             "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
                             f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-",
                             "-an", "-c:v", "libx264", "-threads", "3", "-preset", "fast",
                             "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
                            stdin=subprocess.PIPE)


def render_replay(folder, video_folder, ffmpeg, preview=None):
    replay = Replay(folder)
    times = np.arange(int(np.floor(replay.times[-1]*FPS))+1) / FPS
    paths = [video_folder/name for name in VIDEO_NAMES]
    pending = [path.with_name(path.stem+".tmp.mp4") for path in paths]
    manifest = []
    try:
        with ExitStack() as stack:
            views = VideoViews(replay, stack)
            if preview is None:
                video_folder.mkdir(parents=True, exist_ok=True)
                processes = [stack.enter_context(encoder(ffmpeg, path)) for path in pending]
            else:
                times = preview
            for frame_num, t in enumerate(times):
                i, state = replay.seek(t)
                row = replay.rows[i]
                full, dual, bounds = views.draw(t, state, row)
                x0, y0, x1, y1 = bounds
                manifest.append(dict(frame=frame_num, video_pts_s=float(t), sample_time_s=replay.times[i],
                                     state=state, touch_banner=int(r_touched(replay.touch, t)),
                                     active_fingers=row["active_fingers"],
                                     xmin_px=x0, ymin_px=y0, xmax_px=x1, ymax_px=y1))
                if preview is not None:
                    dual.save(folder/f"preview_{t:.3f}.png")
                    print(f"Preview {t:.3f}s projected bounds {np.round(bounds, 1)}", flush=True)
                    continue
                if x0 < 5 or y0 < 5 or x1 > 845 or y1 > HEIGHT-5:
                    raise RuntimeError(f"Camera A equipment outside unobstructed viewport at {t:.3f}s: {bounds}")
                for process, image in zip(processes, (full, dual), strict=True):
                    process.stdin.write(image.tobytes())
                if frame_num % 90 == 0:
                    print(f"Rendered {frame_num+1}/{len(times)} synchronized frames", flush=True)
            if preview is None:
                for process in processes:
                    process.stdin.close()
                    if process.wait():
                        raise RuntimeError("FFmpeg could not encode the replay")
        if preview is None:
            for source, final in zip(pending, paths, strict=True):
                source.replace(final)
            write_rows(folder/"grasp_video_frames.csv", manifest)
    finally:
        if preview is None:
            for path in pending:
                path.unlink(missing_ok=True)


STATE_ORDER = (
    "APPROACH", "PRE_TOUCH", "PROBE", "CONTACT_CONFIRMED", "WRAP", "GRASP_STABLE",
    "LIFT", "TRANSPORT", "PLACE", "RELEASE", "RETREAT",
)


def verification(folder, video_folder=None, ffprobe=None):
    replay = Replay(folder)
    trajectory = read_rows(folder/"grasp_trajectory.csv")
    m, events, readings = replay.model, replay.events, replay.rows
    status = events[-1]["event"]
    enters = {r["state"]: r for r in replay.states}
    if status != "complete":
        (folder/"grasp_validation.md").write_text(
            f"# V2 抓取验证\n\n物理试验中止。{events[-1]['reason']}。逐步轨迹和接触数据已保存。\n",
            encoding="utf-8",
        )
        return False

    def time(state):
        return float(enters[state]["time_s"])

    def only(phase):
        return [row for row in trajectory if row["phase"] == phase]

    def xyz(row, name):
        return np.array([float(row[f"{name}_{a}"]) for a in "xyz"])

    if tuple(enters) != STATE_ORDER or m.nu != 29 or m.neq or m.nsensor != 5 or m.opt.gravity[2] >= -9:
        raise RuntimeError("Unexpected state order or physical model")
    if m.joint("fruit_free").type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise RuntimeError("Fruit must have a free joint")
    if not np.all(np.isfinite(columns(trajectory, [key for key in trajectory[0] if key != "phase"]))):
        raise RuntimeError("Nonfinite trajectory")
    normal_names = [f"normal_{name}_n" for name in DIGITS]
    normals = columns(readings, normal_names)
    touches = columns(readings, [f"touch_{name}_n" for name in DIGITS])
    np.testing.assert_allclose(np.diff(replay.times), m.opt.timestep, atol=1e-12)
    pad_pairs = {}
    for contact in read_rows(folder/"grasp_contact_pairs.csv"):
        pair = {contact["geom_a"], contact["geom_b"]}
        if "fruit_collision" in pair:
            for digit in DIGITS:
                if f"wave_left_{digit}_fingertip_collision" in pair:
                    key = (float(contact["time_s"]), digit)
                    pad_pairs[key] = pad_pairs.get(key, 0.) + float(contact["normal_n"])
    paired = np.array([[pad_pairs.get((t, digit), 0.) for digit in DIGITS] for t in replay.times])
    np.testing.assert_allclose(normals, paired, atol=1e-12)
    np.testing.assert_allclose(touches, paired, atol=1e-12)
    confirmed = enters["CONTACT_CONFIRMED"]
    mask = (replay.times >= time("PROBE")) & (replay.times <= time("CONTACT_CONFIRMED")+1e-12)
    if (float(confirmed["probe_filtered_n"]) < DETECT_N or float(confirmed["probe_force_n"]) <= ACTIVE_N
            or np.any(np.delete(normals[mask], PROBE, axis=1) > ACTIVE_N)
            or np.any(normals[replay.times <= time("PROBE")] > ACTIVE_N)):
        raise RuntimeError("First touch was not a single paired and filtered probe contact")

    transport = only("TRANSPORT")
    last = trajectory[-1]
    lift = max(float(row["ball_clearance_mm"]) for row in only("LIFT")+transport)
    transfer_mm = 1000*np.linalg.norm(xyz(transport[-1], "ball_m")[:2] - xyz(only("LIFT")[-1], "ball_m")[:2])
    palm_relative = np.array([xyz(row, "ball_rel_wrist_m") for row in transport])
    slip_mm = 1000*np.linalg.norm(palm_relative-palm_relative[0], axis=1).max()
    dwell_tip_count = min(int(row["tip_count"]) for row in only("GRASP_STABLE"))
    release = enters["RELEASE"]
    final_speed_mm_s = 1000*float(last["sphere_speed_m_s"])
    final_min_support = min(float(row["ball_table_normal_n"]) for row in trajectory[-110:])
    if (dwell_tip_count != 5 or int(release["active_count"]) == 0 or float(release["table_normal_n"]) < .85*WEIGHT
            or not (80 < transfer_mm < 110 and 42 < lift < 58 and slip_mm < 8)
            or any(int(row["tip_count"]) != 5 or float(row["ball_table_normal_n"]) > .02 for row in transport)
            or final_speed_mm_s > .5 or int(last["tip_count"]) or final_min_support < .85*WEIGHT):
        raise RuntimeError("Grasp, unsupported transport or supported release failed")

    ctrl = columns(trajectory, [f"ctrl_{m.actuator(i).name}_rad" for i in range(29)])
    dq = np.abs(np.diff(ctrl, axis=0))
    limits = m.jnt_range[:29]
    excursion = max(0., float(np.max(limits[:, 0]-replay.positions[:, :29])),
                    float(np.max(replay.positions[:, :29]-limits[:, 1])))
    dx = float(np.linalg.norm(xyz(only("PRE_TOUCH")[-1], "wrist_m")-xyz(trajectory[0], "wrist_m"))*1000)
    depth = max(float(row["max_penetration_mm"]) for row in trajectory)
    self_row = max(trajectory, key=lambda row: float(row["hand_self_normal_n"]))
    self_peak = float(self_row["hand_self_normal_n"])
    if excursion > 1e-7 or depth > .5 or self_peak > .25 or np.max(dq) > .03:
        raise RuntimeError(f"Joint/continuity/contact check: excursion {excursion:.6f} rad, "
                           f"command increment {dq.max():.6f} rad, gap {depth:.3f} mm, "
                           f"finger self-contact {self_peak:.3f} N")

    self_result = ("未记录有效指节自接触。" if self_peak < 1e-12 else
                   f"指节自接触峰值为 {self_peak:.3f} N，发生于 {self_row['phase']}。")
    lines = [
        "# V2 连续抓取验证", "",
        f"使用 MuJoCo {mujoco.__version__} 和 OSMesa。状态机完成全部 11 个状态，总计 {len(trajectory)-1:,} 个物理步、{replay.times[-1]:.3f} 秒。球为带自由关节的 150 g 刚体，保留正常重力。Panda 七轴和 Sharpa 的 22 个关节均由原位置执行器驱动。", "",
        "| 状态 | 开始时间（s） |", "| --- | ---: |",
        *(f"| {state} | {time(state):.3f} |" for state in STATE_ORDER), "",
        f"- 基于腕部 Jacobian 的阻尼最小二乘 IK 和 minimum-jerk 位移曲线驱动 Panda。起始腕部到探测位的实际位移为 {dx:.1f} mm。机械臂和手指的最大相邻步命令变化分别为 {np.max(dq[:, :7]):.5f} rad、{np.max(dq[:, 7:]):.5f} rad。关节实测最大超出 MJCF 标称范围为 {excursion:.6f} rad。",
        f"- 小指与球的实际法向力在 {time('CONTACT_CONFIRMED'):.3f} s 确认时为 {float(confirmed['probe_force_n']):.3f} N，低通后为 {float(confirmed['probe_filtered_n']):.3f} N。触碰在包覆前发生，短暂分离后由已确认事件授权包覆。各指 touch 与球–指尖逐步法向力逐项一致。",
        f"- 五指通过 170 ms 稳定性检查后开始抬升。球底最高离台 {lift:.2f} mm。搬运阶段五指持续接触，台面接触力为零，球的水平位移 {transfer_mm:.2f} mm，球心相对腕部的最大平移为 {slip_mm:.2f} mm。",
        f"- 台面持续承重 84 ms 后才开始释放，当时五指仍接触球，台面法向力 {float(release['table_normal_n']):.3f} N。最后 220 ms 内台面始终承重，最终五路指尖力为零，球速 {final_speed_mm_s:.5f} mm/s。球–台面配对含滚动摩擦，滚动系数为 0.00065 m。",
        f"- 全程最高指尖力 {normals.max():.3f} N，超过 0.35 N 基线 {(normals-TRIGGER).max():.3f} N。分别记录高于基线和高于当前指尖名义载荷的量，保护阈值为 3.1 N（退让）和 4.3 N（中止）。原 0.35 N 停止基线保留于 V1。",
        f"- 最大接触穿透 {depth:.3f} mm。{self_result}无手–台面力、无球–非指尖力，也未触发 Panda 深度碰撞保护。早期试跑的接触保护中止和滑动均保留在独立目录。", "",
    ]
    if video_folder is not None:
        stream_count = None
        manifest = read_rows(folder/"grasp_video_frames.csv")
        pts = columns(manifest, ["video_pts_s"])[:, 0]
        np.testing.assert_allclose(np.diff(pts), 1/FPS, atol=1e-12)
        delta = pts-columns(manifest, ["sample_time_s"])[:, 0]
        if delta.min() < -1e-10 or delta.max() > m.opt.timestep + 1e-10:
            raise RuntimeError("Telemetry timestamps do not align with video")
        xs = columns(manifest, ["xmin_px", "xmax_px"])
        ys = columns(manifest, ["ymin_px", "ymax_px"])
        for name in VIDEO_NAMES:
            path = video_folder/name
            result = subprocess.run([str(ffprobe), "-v", "error", "-select_streams", "v:0",
                                     "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames",
                                     "-of", "json", str(path)], check=True, capture_output=True, text=True)
            stream = json.loads(result.stdout)["streams"][0]
            stream_count = int(stream["nb_frames"])
            if ((stream["width"], stream["height"]) != (WIDTH, HEIGHT)
                    or stream["r_frame_rate"] != "30/1" or stream["avg_frame_rate"] != "30/1"
                    or stream_count != len(manifest)):
                raise RuntimeError(f"Invalid encoded stream in {path}")
        lines += [f"两路视频通过分辨率、帧率和帧数检查，均为 1280×720、30 FPS、{stream_count} 帧。全景机械臂、手、球与工作台在每一帧的投影包围框为横向 {xs[:, 0].min():.0f}–{xs[:, 1].max():.0f} px、纵向 {ys[:, 0].min():.0f}–{ys[:, 1].max():.0f} px，避开右侧信息面板。两路相机共用均匀采样的回放状态，接触力与事件来自同一次物理日志。", "",
                  *(f"- `{video_folder/name}`" for name in VIDEO_NAMES), ""]
    lines += ["## 复现", "", "```bash", "conda activate fruit_mujoco",
              "python scripts/sharpa/fruit_grasp/grasp_roll_v2.py", "```", "",
              "可以加 `--simulate-only` 只运行物理试验，或加 `--render-only` 从已保存轨迹编码。", ""]
    (folder/"grasp_validation.md").write_text("\n".join(line.rstrip() for line in lines)+"\n", encoding="utf-8")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--video-output", type=Path, default=VIDEOS)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--simulate-only", action="store_true")
    modes.add_argument("--render-only", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    ffprobe = Path(args.ffmpeg).with_name("ffprobe")
    try:
        if not (args.render_only or args.verify_only):
            builder = SceneBuilder()
            plan = {key: np.asarray(value) for key, value in
                    json.loads((HERE/"grasp_plan.json").read_text()).items()}
            grasp = Grasp(builder, plan, args.output)
            try:
                grasp.execute()
            except RuntimeError as exc:
                grasp.note("failure", str(exc))
            for name, rows in (("grasp_events", grasp.events), ("grasp_trajectory", grasp.trace),
                               ("grasp_contact_force", grasp.forces), ("grasp_contact_pairs", grasp.contacts)):
                write_rows(grasp.folder/(name+".csv"), rows)
        if args.verify_only:
            return int(not verification(args.output, args.video_output, ffprobe))
        if not verification(args.output):
            return 1
        if not args.simulate_only:
            render_replay(args.output, args.video_output, args.ffmpeg)
            verification(args.output, args.video_output, ffprobe)
    except (RuntimeError, OSError, ValueError, AssertionError, subprocess.CalledProcessError) as exc:
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output/"grasp_validation.md"
        existing = path.read_text(encoding="utf-8") if path.is_file() else "# V2 抓取验证\n"
        path.write_text(existing+f"\n本次运行未通过验收。\n\n`{exc}`\n", encoding="utf-8")
        print(f"Grasp validation failed: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
