"""Run checks on the exported scene and drive every Wave actuator in simulation."""

from collections import Counter
import unittest

import mujoco
import numpy as np

from build_panda_sharpa import MODEL_XML, PANDA, PREFIX, WAVE, WRIST_OFFSET, home_data


DIGITS = {"thumb": 5, "index": 4, "middle": 4, "ring": 4, "pinky": 5}
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def run_motion(model, data, targets, steps):
    """Ramp new actuator targets over 150 steps, then let the pose settle."""
    start_time = data.time
    start_ctrl = data.ctrl.copy()
    end_ctrl = start_ctrl.copy()
    for actuator, target in targets.items():
        end_ctrl[actuator] = target
    worst = 0.0
    peak_contacts = 0
    positions = np.empty((steps, model.nq))
    for i in range(steps):
        data.ctrl[:] = start_ctrl + min(1, (i + 1) / 150) * (end_ctrl - start_ctrl)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise AssertionError(f"Nonfinite simulation state at step {i + 1}")
        if (np.any(data.qpos < model.jnt_range[:, 0] - .002)
                or np.any(data.qpos > model.jnt_range[:, 1] + .002)):
            raise AssertionError(f"Joint limit violation at step {i + 1}")
        worst = min(worst, min((contact.dist for contact in data.contact), default=0))
        peak_contacts = max(peak_contacts, data.ncon)
        positions[i] = data.qpos
    if np.any(data.warning.number) or not np.isclose(data.time - start_time, steps * model.opt.timestep):
        raise AssertionError("MuJoCo reported a warning or reset during motion")
    return -worst, peak_contacts, positions


def mesh_z_bounds(model, data, body, site):
    z = []
    axis = site.xmat.reshape(3, 3)[:, 2]
    for geom in np.flatnonzero(model.geom_bodyid == body):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        z.extend(vertices @ (rotation.T @ axis) + (data.geom_xpos[geom] - site.xpos) @ axis)
    return min(z), max(z)


class PandaSharpaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(MODEL_XML))
        cls.arm = mujoco.MjModel.from_xml_path(str(PANDA))
        cls.wave = mujoco.MjModel.from_xml_path(str(WAVE))

    def test_official_joints_limits_and_fingertip_collisions(self):
        model = self.model
        self.assertEqual((model.njnt, model.nu, model.nq, model.nv), (29, 29, 29, 29))
        self.assertEqual((self.arm.njnt, self.wave.njnt), (7, 22))
        self.assertEqual(model.nsensor, 0)
        np.testing.assert_allclose(model.key("home").qpos[:7], self.arm.key("home").qpos)
        np.testing.assert_allclose(model.key("home").ctrl[:7], self.arm.key("home").ctrl)

        hand_axes = Counter()
        for source, prefix in ((self.arm, ""), (self.wave, PREFIX)):
            for i in range(source.njnt):
                original = source.joint(i)
                j = model.joint(prefix + original.name)
                np.testing.assert_allclose(j.axis, original.axis, atol=1e-8)
                np.testing.assert_allclose(j.range, original.range, atol=1e-8)
                if prefix:
                    hand_axes[original.name.split("_")[1]] += 1
            for i in range(source.nu):
                original = source.actuator(i)
                a = model.actuator(prefix + original.name)
                joint_name = source.joint(int(original.trnid[0])).name
                self.assertEqual(int(a.trnid[0]), model.joint(prefix + joint_name).id)
                np.testing.assert_allclose(a.ctrlrange, original.ctrlrange, atol=1e-8)
                np.testing.assert_allclose(a.forcerange, original.forcerange, atol=1e-8)
        self.assertEqual(dict(hand_axes), DIGITS)
        for digit in DIGITS:
            tip = f"left_{digit}_fingertip"
            original = self.wave.geom(tip + "_collision")
            geom = model.geom(PREFIX + tip + "_collision")
            self.assertEqual(int(geom.type[0]), mujoco.mjtGeom.mjGEOM_CAPSULE)
            self.assertEqual(int(geom.bodyid[0]), int(model.site(PREFIX + tip).bodyid[0]))
            self.assertEqual((int(geom.contype[0]), int(geom.conaffinity[0])), (1, 1))
            np.testing.assert_allclose(geom.size, original.size)
            np.testing.assert_allclose(geom.solref, original.solref)

    def test_rigid_wrist_clearance_and_stable_home(self):
        model = self.model
        data = home_data(model)
        mount = data.site("attachment_site")
        wrist = data.site(PREFIX + "wrist_site")
        root = model.body(PREFIX + "left_hand_C_MC")
        self.assertEqual(int(root.parentid[0]), model.body("attachment").id)
        self.assertEqual(int(root.jntnum[0]), 0)
        np.testing.assert_allclose(wrist.xmat, mount.xmat, atol=1e-8)
        local = mount.xmat.reshape(3, 3).T @ (wrist.xpos - mount.xpos)
        np.testing.assert_allclose(local, [0, 0, WRIST_OFFSET], atol=1e-8)
        _, flange_end = mesh_z_bounds(model, data, model.body("link7").id, mount)
        hand_start, _ = mesh_z_bounds(model, data, root.id, mount)
        self.assertGreater(hand_start - flange_end, .001)
        flange = np.flatnonzero((model.geom_group == 3)
                                & (model.geom_bodyid == model.body("link7").id))
        hand = [g for g in np.flatnonzero(model.geom_group == 3)
                if model.body(int(model.geom_bodyid[g])).name.startswith(PREFIX)]
        distance = min(mujoco.mj_geomDistance(model, data, i, j, 1., None)
                       for i in flange for j in hand)
        self.assertGreater(distance, .001)
        self.assertEqual(data.ncon, 0)
        official_mass = mujoco.mj_getTotalmass(self.wave)
        for b in self.wave.body_mass[1:]:
            self.assertGreater(b, 0)
        hand_mass = sum(model.body_mass[i] for i in range(1, model.nbody)
                        if model.body(i).name.startswith(PREFIX))
        self.assertAlmostEqual(hand_mass, official_mass, places=6)
        adapter_mass = float(model.body("attachment").mass[0])
        self.assertGreater(adapter_mass, 0)
        _, contacts, _ = run_motion(model, data, {}, 850)
        self.assertEqual(contacts, 0)
        self.assertLess(np.max(np.abs(data.qvel)), .005)
        print(f"Home: 850 steps, zero contacts, mesh axial clearance {(hand_start-flange_end)*1000:.2f} mm, "
              f"collision clearance {distance*1000:.2f} mm; "
              f"Wave {hand_mass:.5f} kg, adapter {adapter_mass:.5f} kg.")

    def test_each_actuator_moves_its_digit_independently(self):
        model = self.model
        neutral = home_data(model)
        run_motion(model, neutral, {}, 850)
        state = np.empty(mujoco.mj_stateSize(model, STATE))
        mujoco.mj_getState(model, neutral, state, STATE)
        cases = Counter()
        worst_depth = max_error = max_other_motion = 0.0
        for a in range(self.arm.nu, model.nu):
            name = model.actuator(a).name
            joint = int(model.actuator_trnid[a, 0])
            digit = name.split("_")[2]
            abduction = digit != "thumb" and name.endswith("_MCP_AA")
            other_digits = [j for j in range(self.arm.njnt, model.njnt)
                            if not model.joint(j).name.startswith(f"{PREFIX}left_{digit}_")]
            idle_axes = [j for j in range(self.arm.njnt, model.njnt) if j != joint]
            low, high = model.actuator_ctrlrange[a]
            cap = .15 if abduction else .25
            for bound in (low, high):
                if bound == 0:
                    continue
                target = np.sign(bound) * min(cap, .8 * abs(bound), .4 * (high - low))
                with self.subTest(actuator=name, target=target):
                    data = mujoco.MjData(model)
                    mujoco.mj_setState(model, data, state, STATE)
                    mujoco.mj_forward(model, data)
                    if abduction:
                        # Ring needs more flexion to clear the pinky on positive abduction.
                        flex = model.actuator(f"{PREFIX}left_{digit}_MCP_FE").id
                        flex_target = .85 if digit == "ring" else .55
                        prep_depth, _, _ = run_motion(model, data, {flex: flex_target}, 420)
                        self.assertLess(prep_depth, .001)
                        worst_depth = max(worst_depth, prep_depth)
                    start = data.qpos.copy()
                    depth, _, positions = run_motion(model, data, {a: target}, 650)
                    motion = positions - start
                    error = abs(data.qpos[joint] - target)
                    other_motion = np.max(np.abs(motion[:, other_digits]))
                    self.assertGreater(motion[-1, joint] * np.sign(target), .70 * abs(target))
                    self.assertLess(error, .03)
                    self.assertLess(other_motion, .020)
                    self.assertLess(np.max(np.abs(motion[:, idle_axes])), .030)
                    self.assertLess(depth, .001)
                    cases[digit] += 1
                    worst_depth = max(worst_depth, depth)
                    max_error = max(max_error, error)
                    max_other_motion = max(max_other_motion, other_motion)
        print(f"Tracking trials by digit: {dict(cases)}; worst error {max_error:.4f} rad; "
              f"other-digit motion {max_other_motion:.4f} rad; penetration {worst_depth*1000:.3f} mm.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
