import unittest

import numpy as np

from fruit_sorting.sensing.tactile import TactileMonitor, TactileSettings
from fruit_sorting.control.adaptive_force import ForceController, ForceSettings


class TactileTest(unittest.TestCase):
    def setUp(self):
        self.monitor = TactileMonitor(TactileSettings(.1, .5, .2, .1, .2, .5, 4., 6.),
                                      left=(1, 2), right=(0,))

    def test_debounce_hysteresis_and_loss_edge(self):
        m = self.monitor
        m.update(0., (0., 0., 0.))
        self.assertFalse(m.update(.1, (2., 0., 0.)).contact_detected)
        self.assertTrue(m.update(.2, (2., 2., 0.)).single_side_contact)
        self.assertTrue(m.update(.3, (2., 2., 0.)).bilateral_contact)
        self.assertTrue(m.update(.4, (.3, 2., 0.)).bilateral_contact)
        m.update(.5, (0., 2., 0.))
        m.update(.6, (0., 2., 0.))
        self.assertTrue(m.update(.8, (0., 2., 0.)).contact_lost)
        self.assertFalse(m.update(.9, (0., 2., 0.)).contact_lost)

    def test_raw_peak_and_invalid_sample_survive_filter(self):
        m = self.monitor
        m.update(0., (0., 0., 0.))
        peak = m.update(.01, (5., 1., 0.))
        self.assertEqual(peak.raw_right_force, 5.)
        self.assertLess(peak.right_force, 1.)
        self.assertTrue(peak.abnormal_force)
        self.assertTrue(m.update(.02, (np.nan, 0., 0.)).invalid_sample)
        m.reset()
        state = m.update(0., (0., 0., 0.))
        self.assertEqual(state.total_force, 0.)
        self.assertFalse(state.contact_lost or state.abnormal_force)

    def test_group_imbalance_and_invalid_configuration(self):
        m = self.monitor
        m.update(0., (4., 1., 0.))
        state = m.update(.2, (4., 1., 0.))
        self.assertAlmostEqual(state.force_imbalance, .6)
        self.assertTrue(state.imbalanced)
        with self.assertRaises(ValueError):
            m.update(.1, (4., 1., 0.))


class ForceTest(unittest.TestCase):
    def test_seeking_proportional_deadband_and_rates(self):
        c = ForceController(ForceSettings(.3, .15, .05, .2, .1, .2, .5, -.3, .24),
                            (1., 1., 1., 1.))
        initial = np.zeros(4)
        seeking = c.update(initial, (0., .5, .5, .5), False, (0., .5, .5, .5), .1)
        self.assertAlmostEqual(seeking[0], .015)
        np.testing.assert_allclose(seeking[1:], 0.)
        adjusted = c.update(initial, (.5, 1.01, 1.5, 1.), True, (.5, 1.01, 1.5, 2.1), .1)
        np.testing.assert_allclose(adjusted, (.01, 0., -.01, -.02))
        bounded = c.update(np.full(4, .24), (0.,) * 4, False, (0.,) * 4, .1)
        np.testing.assert_allclose(bounded, .24)


class OutcomeTest(unittest.TestCase):
    def test_failed_placement_preserves_successful_lift_and_transport(self):
        from fruit_sorting.evaluation.tactile_benchmark import TrialEvaluation

        config = dict(clearance_m=.04, required_hold_s=.2, maximum_air_support_n=.02,
                      minimum_transport_m=.08, drop_clearance_m=.005, drop_dwell_s=.1,
                      release_speed_m_s=.004, release_clearance_m=.002,
                      release_position_tolerance_m=.02)
        evaluator = TrialEvaluation(config, .1, (0., 0.), (.09, 0.))
        for _ in range(3):
            evaluator.update("HOLD", .05, 0., (0., 0.))
        evaluator.update("TRANSPORT", .05, 0., (.09, 0.))
        evaluator.finish(False, .05, 0., (.09, 0.), True, False)
        self.assertTrue(evaluator.grasp_success)
        self.assertTrue(evaluator.transport_success)
        self.assertFalse(evaluator.success)
        evaluator.update("TRANSPORT", 0., 1.5, (.09, 0.))
        self.assertTrue(evaluator.dropped)
        self.assertTrue(evaluator.transport_success)


class ObservationTest(unittest.TestCase):
    def test_optical_target_converts_position_and_orientation_to_world(self):
        from fruit_sorting.perception.fruit_observation import FrameTransform, FruitObservation

        result = FruitObservation("F01", "apple", (1, 0, 0), (.07, .07, .07), (0, 1, 0),
                                  (1, 0, 0, 0), .8, "camera_optical", 2.)
        transform = FrameTransform("camera_optical", (1, 2, 3), (2**-.5, 0, 0, 2**-.5))
        world = transform.to_world(result)
        np.testing.assert_allclose(world.position, (1, 3, 3))
        np.testing.assert_allclose(world.grasp_position, (0, 2, 3), atol=1e-12)
        np.testing.assert_allclose(world.grasp_quaternion, transform.rotation_wxyz)
        self.assertEqual(world.frame_id, "world")
        self.assertEqual(world.timestamp, result.timestamp)
        with self.assertRaises(ValueError):
            transform.to_world(world)

    def test_rejects_invalid_quaternion_and_confidence(self):
        from fruit_sorting.perception.fruit_observation import FruitObservation

        arguments = ("F01", "apple", (0, 0, 0), (.07, .07, .07), (0, 0, 0))
        with self.assertRaises(ValueError):
            FruitObservation(*arguments, (0, 0, 0, 0), .8, "world", 0.)
        with self.assertRaises(ValueError):
            FruitObservation(*arguments, (1, 0, 0, 0), 1.2, "world", 0.)
