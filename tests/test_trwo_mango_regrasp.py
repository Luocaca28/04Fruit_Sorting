from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))

from trwo_mango_regrasp import RegraspStop, require_release_support, table_support_confirmed


def row(load):
    return {"ball_table_normal_n": load}


def test_single_table_impulse_does_not_authorize_opening():
    assert not table_support_confirmed([row(0.)] * 39 + [row(4.)], 4., .002)
    assert not table_support_confirmed([row(4.)] * 39, 4., .002)


def test_sustained_support_is_measured_against_existing_weight():
    assert table_support_confirmed([row(3.86), row(3.78)] * 20, 4., .002)
    assert not table_support_confirmed([row(3.86), row(3.0)] * 20, 4., .002)
    assert not table_support_confirmed([row(4.)] * 40, 0., .002)
    assert not table_support_confirmed([row(5.)] * 40, 4., .002)


def test_release_is_interrupted_on_lost_support():
    require_release_support(row(3.7), 4.)
    with pytest.raises(RegraspStop, match="table support"):
        require_release_support(row(.9), 4.)
