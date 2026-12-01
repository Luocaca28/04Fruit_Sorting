"""Contract checks for the Day 3 stationary hold and its acceptance metrics."""
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day3_hold import HoldScene, HOLD_SECONDS, evaluate_hold


class HoldTests(unittest.TestCase):
    def test_hold_commands_fixed_wrist_and_live_finger_feedback(self):
        class Fake:
            dt = .002
            cfg = {"hold_duration_s": 2.2}
            data = SimpleNamespace(time=10.0, site_xpos=np.zeros((1, 3)),
                                   site_xmat=np.eye(3).reshape(1, 9))
            wrist = 0
            state = "LIFT"
            trace = []
            def __init__(self):
                self.offsets = []
                self.feedback = 0
                self.guards = 0
            def stage(self, name, reason):
                self.state = name
            def wrap_hand(self):
                self.feedback += 1
                return [self.feedback]
            def tick(self, hand, offset):
                self.offsets.append(tuple(offset))
                self.data.time += self.dt
            def alive_in_grasp(self):
                self.guards += 1
            def check_hold(self):
                self.guards += 1
        fake = Fake()
        HoldScene.after_lift(fake)
        self.assertEqual(fake.state, "HOLD")
        self.assertEqual(len(fake.offsets), 1100)
        self.assertEqual(fake.feedback, 1100)
        self.assertEqual(fake.guards, 2200)
        self.assertEqual(set(fake.offsets), {(0.0, 0.0, .05)})
        self.assertAlmostEqual(fake.data.time, 10 + HOLD_SECONDS)

    def test_hold_rejects_support_or_slip_and_reports_real_samples(self):
        rows = [dict(phase="HOLD", time_s=10.0+i*.002,
                     ball_clearance_mm=45.0, relative_slip_mm=2.0,
                     ball_table_normal_n=0.0, tip_count=5,
                     hand_self_normal_n=0.0, ball_nonpad_normal_n=0.0,
                     hand_table_normal_n=0.0,
                     **{f"normal_{d}_n": x for d, x in zip(
                         ("thumb", "index", "middle", "ring", "pinky"),
                         (1.1, .8, .7, .6, .5))}) for i in range(1100)]
        result = evaluate_hold(rows, 2.2, .011, 3.0, .02)
        self.assertTrue(result["passed"])
        self.assertEqual(result["samples"], 1100)
        self.assertEqual(result["min_clearance_mm"], 45.0)
        self.assertEqual(result["max_slip_mm"], 2.0)
        self.assertNotEqual(result["peak_finger_normal_n"]["thumb"],
                            result["peak_finger_normal_n"]["pinky"])
        rows[500]["ball_table_normal_n"] = .03
        self.assertFalse(evaluate_hold(rows, 2.2, .011, 3.0, .02)["passed"])
        rows[500]["ball_table_normal_n"] = 0.0
        rows[500]["relative_slip_mm"] = 12.0
        self.assertFalse(evaluate_hold(rows, 2.2, .011, 3.0, .02)["passed"])


if __name__ == "__main__":
    unittest.main()
