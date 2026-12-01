from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/sharpa/mango"))

from gwgp_mango_control import (
    MangoReflexWrenchController, ReflexWrenchController, bounded_mango_progress,
)


def test_fast_progress_respects_force_rate_mask_and_parent_opening():
    before = np.array([.19, .20, .21, .22, .23])
    previous = before + [0., -.01, 0., 0., 0.]
    response = bounded_mango_progress(before, previous, dt=.002,
                                      error_n=np.full(5, .5), reserve_n=np.full(5, .2),
                                      effective=np.array([True, True, True, False, True]),
                                      raw_n=np.array([1., 1., 2., 1., 1.]),
                                      force_slew=np.array([0., 0., 0., 0., 13.]),
                                      room=np.full(5, .02), cap_n=1.95,
                                      slew_limit=12., gain=.6, close_rate=.17)
    np.testing.assert_allclose(response, [.19034, .19, .21, .22, .23])


def test_fast_progress_respects_stock_progress_and_actuator_room():
    before = np.array([.2399, .20, .22, .23, .23])
    response = bounded_mango_progress(before, before, dt=.002,
                                      error_n=np.full(5, .5), reserve_n=np.array([.2, .2, 0., .2, .2]),
                                      effective=np.ones(5, dtype=bool), raw_n=np.ones(5),
                                      force_slew=np.zeros(5), room=np.array([.03, .00012, .03, .0, .03]),
                                      cap_n=1.95, slew_limit=12., gain=.6, close_rate=.17)
    np.testing.assert_allclose(response, [.24, .20012, .22, .23, .23034])


def test_reference_acquisition_defers_to_mango_support_gate(monkeypatch):
    def base_command(self, now, starting_targets, settled_weight_n, soft_limit_n, *, acquire):
        return acquire

    monkeypatch.setattr(ReflexWrenchController, "command", base_command)
    controller = object.__new__(MangoReflexWrenchController)
    controller.free_table_ratio = .12
    controller.context = SimpleNamespace(phase="LIFT", table_n=.47)
    controller.lift_support_confirmed = False
    assert not controller.command(1., np.ones(5), 4., 2., acquire=False)
    controller.lift_support_confirmed = True
    controller.context.table_n = .49
    assert not controller.command(1., np.ones(5), 4., 2., acquire=False)
    controller.context.table_n = .47
    assert controller.command(1., np.ones(5), 4., 2., acquire=False)
    controller.context.phase = "WRAP"
    assert not controller.command(1., np.ones(5), 4., 2., acquire=False)
    assert controller.command(1., np.ones(5), 4., 2., acquire=True)
