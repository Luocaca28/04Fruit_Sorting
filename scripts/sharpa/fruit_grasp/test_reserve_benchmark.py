import json
from pathlib import Path

import numpy as np
import pytest

from fruit_sorting.control.tactile_reflex import ReflexObservation
from reserve_benchmark import assemble_protocol
from trwo_scene import ReflexWrenchController


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/experiments/gwgp_reserve_comparison.json"


def test_formal_reserve_protocol_matches_frozen_controller_and_isolates_conditions():
    suite, reflex, cases = assemble_protocol(ROOT, CONFIG, "formal")
    frozen = json.loads((ROOT / "configs/experiments/trwo_v3.json").read_text(encoding="utf-8"))
    assert reflex == frozen["reflex"]
    assert len(cases) == 5 * 2 * 5 * 4
    assert {case[2] for case in cases} == set(range(171210, 171215))
    assert suite["conditions"]["pulse_050"]["pulse"]["duration_s"] == 0.18
    assert suite["conditions"]["pulse_050_long"]["pulse"]["duration_s"] == 0.30
    assert suite["conditions"]["pulse_070"]["pulse"]["force_world_n"] == [0.0, -0.70, 0.0]
    assert suite["conditions"]["pulse_diagonal_050"]["pulse"]["force_world_n"] == [0.30, -0.40, 0.0]
    for condition, fruit, seed, strategy in cases:
        assert {m for c, f, s, m in cases if (c, f, s) == (condition, fruit, seed)} == {
            "repaired", "ours_v2", "v3_no_reserve", "ours_v3",
        }


def test_protocol_rejects_shadowing_existing_condition(tmp_path):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["extra_conditions"]["standard"] = {}
    source = tmp_path / "new.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="already defined: standard"):
        assemble_protocol(ROOT, source, "formal")


def test_fixed_and_adaptive_have_identical_trigger_for_identical_observations():
    suite, reflex, _ = assemble_protocol(ROOT, CONFIG, "formal")
    both = dict(allocation=suite["allocation"], wrench=suite["wrench"], reflex=reflex)
    fixed = ReflexWrenchController(dict(**both, method="v3_no_reserve")).reflex
    adaptive = ReflexWrenchController(dict(**both, method="ours_v3")).reflex
    baseline = np.array([1.4, .45, .30, .40, .80])
    normal_vectors = np.array([[1, 0, 0], [-1, 0, 0], [-1, -.2, 0], [-1, .2, 0], [-1, 0, 0]])
    for tick in range(36):
        normal = np.array([1.55, .4, .3, .4, .8] if tick < 30 else [1.70, .22, .18, .32, .8])
        utilization = .9 if tick < 30 else 1.3
        frame = ReflexObservation(normal, normal * .75 * utilization, np.zeros(5), np.ones(5),
                                  np.eye(5, 3) * .03, normal_vectors, np.zeros(3), np.full(5, .1))
        for controller in (fixed, adaptive):
            controller.observe(tick * .004, frame)
            controller.command(baseline, 1.95)
        assert (fixed.state, fixed.activations, fixed.started) == (adaptive.state, adaptive.activations, adaptive.started)
        np.testing.assert_array_equal(fixed.risk, adaptive.risk)
    assert fixed.activations == adaptive.activations == 1
    assert 0. < fixed.delta_n.sum() < adaptive.delta_n.sum()
