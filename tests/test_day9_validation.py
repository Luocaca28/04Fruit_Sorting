"""Day 9 safety and evaluation regression checks."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from day9_system import coverage_reason, repeats_completed, carry_guard_reason


def test_near_camera_dropout_fails_closed_but_other_bays_can_continue():
    valid = np.ones((50, 80), dtype=bool)
    valid[10:20, 25:35] = False
    assert coverage_reason([35, 10, 55, 29], valid, 3)
    assert coverage_reason([40, 25, 70, 45], valid, 3) is None
    assert coverage_reason([1, 1, 9, 10], valid, 3) is None


def test_same_infeed_object_cannot_reenter_under_a_new_track_id():
    previous = dict(track_id=3,center_world_m=[.50,.10,.75],long_axis_m=.088,short_axis_m=.065)
    stale = dict(previous, track_id=4,center_world_m=[.502,.101,.75])
    neighbor = dict(stale,center_world_m=[.503,.24,.75])
    assert repeats_completed(stale,[previous])
    assert not repeats_completed(neighbor,[previous])


def test_carry_guards_keep_original_inclusive_limits():
    assert not carry_guard_reason(.011,3.,.011,3.)
    assert carry_guard_reason(.0112,0.,.011,3.)[0] == "CARRY_SLIP"
    assert carry_guard_reason(0.,3.01,.011,3.)[0] == "FINGER_FORCE"


def test_day8_candidate_adapter_has_the_same_scenario_as_day9(monkeypatch):
    from day9_system import Episode, SystemEpisode
    monkeypatch.setattr(Episode, "__init__", lambda *args: None)
    scenario = {"id": "nominal", "seed": 9000}
    assert SystemEpisode(None, {}, scenario, {}, "relief", {}).condition is scenario
