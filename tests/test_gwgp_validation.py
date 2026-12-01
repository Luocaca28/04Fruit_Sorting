from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/sharpa/mango"))

from gwgp_mango import DIGITS, RegraspStop, ValidatedRecovery


def test_wrap_recovery_requires_persistent_weakness_and_low_predicted_support():
    configuration = dict(wrap_verify_after_s=1.2, mismatch_distance_m=.020, mismatch_normal_cosine=.35,
                         mismatch_dwell_s=.085, load_trapped_max_predicted_ratio=.55)
    episode = SimpleNamespace(multifinger_options={"gwgp": configuration})
    events = []
    grasp = SimpleNamespace(episode=episode, prediction={"gwgp_quality": {"support_capacity_n": .72}},
                            initial_weight=1., wrap_start=0., cfg={"soft_force_n": 2.4},
                            record_recovery=lambda event, **data: events.append((event, data)))
    row = dict(time_s=1.3, effective_pads=2, opposition=0., peak_sliding_m_s=0.,
               peak_normal_n=.43, table_support_n=1.12)
    for i, digit in enumerate(DIGITS):
        row[f"{digit}_normal_n"] = .20 if i < 2 else 0.
        row[f"{digit}_normal_cosine"] = .95
        row[f"{digit}_prediction_error_m"] = .005
    for time in (1.3, 1.40, 1.50):
        ValidatedRecovery.check_predicted_contact(grasp, "WRAP", {**row, "time_s": time})
    assert not events
    grasp.prediction["gwgp_quality"]["support_capacity_n"] = .45
    ValidatedRecovery.check_predicted_contact(grasp, "WRAP", {**row, "time_s": 1.56})
    with pytest.raises(RegraspStop):
        ValidatedRecovery.check_predicted_contact(grasp, "WRAP", {**row, "time_s": 1.60})
    assert events[-1][1]["load_trapped"]


def test_retry_envelope_retains_instantaneous_support_guard():
    grasp = SimpleNamespace(trace=[{"ball_table_normal_n": 1.0}] * 40, initial_weight=1., dt=.002,
                            support_weight=lambda: 1., normal=np.zeros(5))
    assert ValidatedRecovery.retry_supported(grasp, True)
    grasp.trace[-1] = {"ball_table_normal_n": 1.08}
    assert not ValidatedRecovery.retry_supported(grasp, True)
    grasp.trace[-1] = {"ball_table_normal_n": 1.}
    grasp.normal[0] = .10
    assert not ValidatedRecovery.retry_supported(grasp, True)


def test_partial_transfer_recovery_returns_to_legacy_guard_below_support_band(monkeypatch):
    from gwgp_mango import PhysicalRegrasp

    hand = np.zeros(22)
    commands = []
    delegated = []
    grasp = ValidatedRecovery()
    grasp.dt = .002
    grasp.trace = [{"ball_table_normal_n": .85, "hand_vertical_support_n": .15}]
    grasp.initial_weight = 1.
    grasp.normal = np.zeros(5)
    grasp.adaptive_opposed_count = 1
    grasp.cfg = {"min_runtime_palm_clearance_m": .006, "soft_force_n": 2.4}
    grasp.commanded_offset = lambda: np.array([0., 0., .004])
    grasp.recovery_palm_gap = lambda: .009
    grasp.stage = lambda *args: None

    def record_tick(captured, offset, *, hold_hand):
        commands.append((captured, offset, hold_hand))
        grasp.trace.append({"ball_table_normal_n": .79, "hand_vertical_support_n": .10})

    grasp.tick = record_tick
    monkeypatch.setattr(PhysicalRegrasp, "recover_table_support",
                        lambda self, phase, captured: delegated.append((phase, captured)))
    grasp.recover_table_support("LIFT", hand)
    assert len(commands) == 1
    assert commands[0][2] is True
    assert len(delegated) == 1 and delegated[0][0] == "LIFT"
    assert delegated[0][1] is hand
