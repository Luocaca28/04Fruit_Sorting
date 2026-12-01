"""Control gates for the independent fine-tuning experiment."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refined_control import OppositionGate, SupportTransfer, imbalance_open_rate, choose_output_folder


class RefinedControlTest(unittest.TestCase):
    def test_pinky_waits_for_sustained_thumb_contact(self):
        gate = OppositionGate(force_n=.02, dwell_s=.02)
        for _ in range(9):
            self.assertFalse(gate.update(.03, .002))
        self.assertFalse(gate.update(0., .002))
        for _ in range(10):
            status = gate.update(.03, .002)
        self.assertTrue(status)
        self.assertTrue(gate.update(0., .002))

    def test_support_transfer_requires_continuous_table_confirmation(self):
        transfer = SupportTransfer(normal_n=1.25, clearance_m=.001,
                                   dwell_s=.05, ramp_s=.4)
        for _ in range(30):
            fraction = transfer.update(0., 0., .002)
        self.assertEqual(fraction, 0.)
        for _ in range(20):
            fraction = transfer.update(1.4, .0004, .002)
        self.assertEqual(fraction, 0.)
        transfer.update(0., .0004, .002)
        for _ in range(35):
            fraction = transfer.update(1.4, .0004, .002)
        self.assertGreater(fraction, 0.)
        self.assertLess(fraction, .1)
        previous = fraction
        fraction = transfer.update(0., .002, .002)
        self.assertLess(fraction, previous)

    def test_imbalance_reduction_is_directional_and_bounded(self):
        self.assertAlmostEqual(imbalance_open_rate([.002, 0.], [.2, 0., 0.],
                                                   .0004, 250., .04), .04)
        self.assertEqual(imbalance_open_rate([.002, 0.], [-.2, 0., 0.],
                                             .0004, 250., .04), 0.)

    def test_existing_result_gets_new_run_folder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(choose_output_folder(root, False, "abc"), root)
            (root/"grasp.xml").touch()
            self.assertEqual(choose_output_folder(root, False, "abc"), root/"run_abc")
            self.assertEqual(choose_output_folder(root, True, "abc"), root)


if __name__ == "__main__":
    unittest.main()
