"""MuJoCo virtual multi-axis tactile adapter with explicit contact ownership."""

from dataclasses import dataclass

import mujoco
import numpy as np


DIGITS = ("thumb", "index", "middle", "ring", "pinky")
KINDS = ("pad_fruit", "hand_fruit_other", "hand_self", "hand_table", "fruit_table", "other")


@dataclass(frozen=True)
class ContactPoint:
    pad_geom: int
    fruit_geom: int
    position_world: np.ndarray
    position_fruit: np.ndarray
    normal_world: np.ndarray
    force_world: np.ndarray
    torque_world: np.ndarray
    normal_force: float
    tangential_force: float
    relative_velocity: np.ndarray


@dataclass(frozen=True)
class FingerContactState:
    finger_id: str
    points: tuple[ContactPoint, ...]
    normal_force: float
    tangential_force: float
    position_world: np.ndarray
    position_fruit: np.ndarray
    normal_world: np.ndarray
    normal_fruit: np.ndarray
    force_world: np.ndarray
    torque_world: np.ndarray
    force_rate: float
    tangent_rate: float
    relative_velocity: np.ndarray
    tangential_speed: float
    closing_speed: float
    contact_duration: float
    confidence: float
    joint_position: tuple[float, ...]
    joint_velocity: tuple[float, ...]
    command: tuple[float, ...]

    @property
    def contact_count(self):
        return len(self.points)

    @property
    def in_contact(self):
        return bool(self.points)


@dataclass(frozen=True)
class ContactFrame:
    fingers: tuple[FingerContactState, ...]
    counts: dict[str, int]
    valid: bool


class ContactEstimator:
    """Force is expressed on the fruit; relative velocity is pad minus fruit."""

    def __init__(self, model, fruit_body, fruit_geoms, pads, hand_geoms, table_geoms):
        self.model = model
        self.fruit_body = fruit_body
        self.fruit_geoms, self.hand, self.table = map(frozenset, (fruit_geoms, hand_geoms, table_geoms))
        self.pads = dict(pads)
        self.joints = [[] for _ in DIGITS]
        for actuator, joint in enumerate(model.actuator_trnid[:, 0]):
            if model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT:
                continue
            name = model.joint(int(joint)).name
            for i, digit in enumerate(DIGITS):
                if name.startswith(f"wave_left_{digit}_"):
                    self.joints[i].append((model.jnt_qposadr[joint], model.jnt_dofadr[joint], actuator))
        self.previous = None
        self.time = None
        self.jac = np.empty((3, model.nv))
        self.wrench = np.zeros(6)

    def kind(self, a, b):
        if a in self.fruit_geoms:
            return self.kind_for_fruit(b)
        if b in self.fruit_geoms:
            return self.kind_for_fruit(a)
        if a in self.hand and b in self.hand:
            return "hand_self"
        if (a in self.hand and b in self.table) or (b in self.hand and a in self.table):
            return "hand_table"
        return "other"

    def kind_for_fruit(self, geom):
        if geom in self.pads:
            return "pad_fruit"
        if geom in self.hand:
            return "hand_fruit_other"
        if geom in self.table:
            return "fruit_table"
        return "other"

    def velocity_at(self, data, position, body):
        mujoco.mj_jac(self.model, data, self.jac, None, position, body)
        return self.jac @ data.qvel

    def update(self, data):
        now = float(data.time)
        dt = 0. if self.time is None else now - self.time
        previous = self.previous if dt > 0. else None
        self.time = now
        points = [[] for _ in DIGITS]
        counts = dict.fromkeys(KINDS, 0)
        center = data.xpos[self.fruit_body]
        rotation = data.xmat[self.fruit_body].reshape(3, 3)
        valid = True
        for index, contact in enumerate(data.contact):
            a, b = map(int, contact.geom)
            if min(a, b) < 0 or contact.efc_address < 0:
                continue
            kind = self.kind(a, b)
            mujoco.mj_contactForce(self.model, data, index, self.wrench)
            if not np.isfinite(self.wrench).all():
                valid = False
                continue
            normal_force = float(self.wrench[0])
            if normal_force <= 1e-6:
                continue
            counts[kind] += 1
            if kind != "pad_fruit":
                continue
            pad, fruit, sign = (a, b, 1.) if a in self.pads else (b, a, -1.)
            position = contact.pos.copy()
            frame = sign * contact.frame.reshape(3, 3).T
            velocity = self.velocity_at(data, position, self.model.geom_bodyid[pad])
            velocity -= self.velocity_at(data, position, self.fruit_body)
            if not (np.isfinite(velocity).all() and np.isfinite(frame).all() and np.isfinite(position).all()):
                valid = False
                continue
            points[self.pads[pad]].append(ContactPoint(
                pad, fruit, position, rotation.T @ (position - center), frame[:, 0],
                frame @ self.wrench[:3], frame @ self.wrench[3:], normal_force,
                float(np.linalg.norm(self.wrench[1:3])), velocity))
        fingers = tuple(self.aggregate(i, group, center, rotation, data, dt,
                                       None if previous is None else previous[i])
                        for i, group in enumerate(points))
        self.previous = fingers
        return ContactFrame(fingers, counts, valid)

    def aggregate(self, i, points, center, rotation, data, dt, previous):
        normal_force = sum(p.normal_force for p in points)
        tangent = sum(p.tangential_force for p in points)
        zero = np.zeros(3)
        position, normal, relative, force, torque = [zero.copy() for _ in range(5)]
        closing = speed = confidence = 0.
        if normal_force:
            for p in points:
                weight = p.normal_force / normal_force
                position += weight * p.position_world
                normal += weight * p.normal_world
                relative += weight * p.relative_velocity
                along = float(p.relative_velocity @ p.normal_world)
                closing += weight * along
                speed += weight * np.linalg.norm(p.relative_velocity - along * p.normal_world)
                force += p.force_world
                torque += p.torque_world + np.cross(p.position_world - center, p.force_world)
            coherence = float(np.linalg.norm(normal))
            normal /= max(coherence, 1e-12)
            confidence = (min(1., normal_force / .25) * coherence)
        duration = (dt + previous.contact_duration if previous and previous.in_contact else 0.) if points else 0.
        rate = (normal_force - previous.normal_force) / dt if previous is not None else 0.
        tangent_rate = (tangent - previous.tangential_force) / dt if previous is not None else 0.
        joint = self.joints[i]
        return FingerContactState(
            DIGITS[i], tuple(points), normal_force, tangent, position,
            rotation.T @ (position - center) if points else zero, normal, rotation.T @ normal,
            force, torque, rate, tangent_rate, relative, float(speed), closing, duration, confidence,
            tuple(float(data.qpos[q]) for q, _, _ in joint),
            tuple(float(data.qvel[v]) for _, v, _ in joint),
            tuple(float(data.ctrl[a]) for _, _, a in joint))
