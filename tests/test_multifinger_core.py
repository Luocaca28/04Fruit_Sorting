from pathlib import Path
from types import SimpleNamespace
import json
import unittest

import mujoco
import numpy as np

from fruit_sorting.control.adaptive_grasp_controller import AdaptiveGraspController
from fruit_sorting.control.force_allocator import ForceAllocator
from fruit_sorting.sensing.contact_estimator import ContactEstimator
from fruit_sorting.sensing.contact_properties import ContactPropertyEstimator, ProbeSample
from fruit_sorting.sensing.slip_estimator import SlipEstimator


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <option gravity="0 0 0"/>
              <worldbody>
                <geom name="table" type="plane" size="1 1 .1"/>
                <body name="thumb" pos="0 0 .019">
                  <freejoint/><geom name="pad" size=".02"/>
                </body>
                <body name="fruit" pos=".038 0 .019" quat=".70710678 0 0 .70710678">
                  <freejoint/><geom name="fruit_geom" size=".02"/>
                </body>
              </worldbody>
            </mujoco>
        """)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def test_fruit_normal_world_and_local_and_table_exclusion(self):
        pad = self.model.geom("pad").id
        fruit = self.model.geom("fruit_geom").id
        estimator = ContactEstimator(self.model, self.model.body("fruit").id, [fruit],
                                     {pad: 0}, {pad}, {self.model.geom("table").id})
        result = estimator.update(self.data)
        thumb = result.fingers[0]
        self.assertTrue(thumb.in_contact)
        self.assertGreater(thumb.normal_force, 0.)
        np.testing.assert_allclose(thumb.normal_world, [1., 0., 0.], atol=1e-6)
        np.testing.assert_allclose(thumb.normal_fruit, [0., -1., 0.], atol=1e-6)
        self.assertEqual(thumb.contact_count, 1)
        self.assertEqual(result.counts["hand_table"], 1)
        self.assertEqual(result.counts["fruit_table"], 1)
        self.assertFalse(result.fingers[1].in_contact)

    def test_force_on_fruit_reverses_with_contact_ownership(self):
        pad = self.model.geom("pad").id
        fruit = self.model.geom("fruit_geom").id
        reversed_estimator = ContactEstimator(self.model, self.model.body("thumb").id, [pad],
                                              {fruit: 0}, {fruit}, {self.model.geom("table").id})
        result = reversed_estimator.update(self.data)
        np.testing.assert_allclose(result.fingers[0].normal_world, [-1., 0., 0.], atol=1e-6)
        self.assertLess(result.fingers[0].force_world[0], 0.)

    def test_world_relative_velocity_uses_pad_minus_fruit(self):
        pad = self.model.geom("pad").id
        estimator = ContactEstimator(self.model, self.model.body("fruit").id,
                                     [self.model.geom("fruit_geom").id], {pad: 0}, {pad},
                                     {self.model.geom("table").id})
        self.data.qvel[7] = .05
        mujoco.mj_forward(self.model, self.data)
        thumb = estimator.update(self.data).fingers[0]
        np.testing.assert_allclose(thumb.relative_velocity, [0., -.05, 0.], atol=1e-8)
        self.data.qpos[7] = .2
        self.data.time += .01
        mujoco.mj_forward(self.model, self.data)
        thumb = estimator.update(self.data).fingers[0]
        self.assertFalse(thumb.in_contact)
        self.assertEqual(thumb.contact_duration, 0.)


class PropertyAndSlipTests(unittest.TestCase):
    def test_stiffness_requires_excitation_and_resets_on_loss(self):
        estimator = ContactPropertyEstimator()
        sample = ProbeSample(1., (0., 0., 0.), (1., 0., 0.), 0.)
        self.assertIsNone(estimator.update(sample, .01).stiffness_n_m)
        for k in range(1, 12):
            sample = ProbeSample(1. + .005 * (k - .5), (0., 0., 0.), (1., 0., 0.), .0005)
            estimate = estimator.update(sample, .01)
        self.assertAlmostEqual(estimate.stiffness_n_m, 1000.)
        self.assertGreater(estimate.confidence, 0.)
        self.assertIsNone(estimator.update(None, .01).stiffness_n_m)

    def test_slip_hysteresis_and_lost_contact(self):
        monitor = SlipEstimator()
        for _ in range(2):
            reading = monitor.update(1., .7, .02, 0., 1, .01)
        self.assertFalse(reading.warning)
        for _ in range(30):
            reading = monitor.update(1., .7, .02, 0., 1, .01)
        self.assertTrue(reading.warning)
        reading = monitor.update(0., 0., 0., 0., 0, .01)
        self.assertTrue(reading.contact_lost)
        self.assertTrue(reading.warning)
        for _ in range(35):
            reading = monitor.update(1., .01, 0., 0., 1, .01)
        self.assertFalse(reading.warning)


class AllocationTests(unittest.TestCase):
    def test_contact_mask_releases_after_dwell_and_keeps_counters(self):
        suite = Path(__file__).resolve().parents[1] / "configs/experiments/adaptive_multifinger.json"
        controller = AdaptiveGraspController(json.loads(suite.read_text())["allocation"])
        normals = ((1., 0., 0.), *((-1., 0., 0.),) * 4)

        def frame(missing=False):
            return SimpleNamespace(valid=True, fingers=[
                SimpleNamespace(normal_force=0. if i == 0 and missing else .7, normal_world=normal,
                                confidence=1., contact_count=int(not (i == 0 and missing)),
                                tangential_force=0., tangential_speed=0., force_rate=0., tangent_rate=0.)
                for i, normal in enumerate(normals)])

        for _ in range(7):
            controller.observe(frame(), .01, False)
        self.assertIsNotNone(controller.command(.07, [.7] * 5, 1.1, 2.4, acquire=True))
        for _ in range(2):
            controller.observe(frame(missing=True), .01, False)
        self.assertGreater(controller.command(.09, [.7] * 5, 1.1, 2.4, acquire=False)[0], .0)
        for _ in range(4):
            controller.observe(frame(missing=True), .01, False)
        self.assertEqual(controller.command(.13, [.7] * 5, 1.1, 2.4, acquire=False)[0], .0)
        self.assertFalse(controller.allocation.feasible)
        controller.reset_commands()
        self.assertEqual(controller.solve_count, 3)
        self.assertEqual(controller.infeasible_count, 1)

    def test_overload_mask_slew_and_joint_support(self):
        allocator = ForceAllocator(slew_n_s=2.)
        seed = np.array([1., .8, .8, .8, .8])
        result = allocator.solve(seed, [1.4, .8, .8, .8, 0.], [True, True, True, True, False],
                                 [1., .7, .7, .7, 0.], [0., 0., .5, 0., 0.], np.ones(5),
                                 np.full(5, 1.3), 2.9, .1)
        self.assertEqual(result.targets[4], 0.)
        self.assertLess(result.targets[0], seed[0])
        self.assertTrue(np.all(np.abs(result.targets[:4] - seed[:4]) <= .2 + 1e-9))
        self.assertGreaterEqual(result.targets[:4] @ [1., .7, .7, .7], 2.9 - 1e-8)
        self.assertTrue(result.feasible)

    def test_infeasible_does_not_saturate_all_fingers(self):
        reference = np.array([.5, .5, .5, .5, .5])
        result = ForceAllocator().solve(reference, reference, [True, False, False, False, False],
                                        [0., 0., 0., 0., 0.], np.zeros(5), np.ones(5), np.ones(5), 2., .02)
        self.assertFalse(result.feasible)
        np.testing.assert_allclose(result.targets, [.5, 0., 0., 0., 0.])


if __name__ == "__main__":
    unittest.main()
