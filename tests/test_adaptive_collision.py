"""Multipart fruit contacts must reach the unchanged B sample handler."""

from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sharpa/mango"))
from adaptive_collision import MultipartGraspMixin, _FruitCollisionIDs, summarize_contacts

SCENE = """<mujoco><worldbody>
  <geom name="table" type="plane" size="1 1 .1"/>
  <geom name="pad" type="sphere" size=".02" pos="0 .038 .023"/>
  <body name="fruit" pos="0 0 .020"><freejoint/>
    <geom name="primary" type="sphere" size=".021" pos="-.006 0 0"/>
    <geom name="second" type="sphere" size=".021" pos=".006 0 0"/>
  </body>
</worldbody></mujoco>"""


def test_multipart_force_uses_every_solver_row_with_contact_sign():
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fruit = model.body("fruit").id
    pieces = [model.geom(name).id for name in ("primary", "second")]
    pad, table = [model.geom(name).id for name in ("pad", "table")]
    measurement = summarize_contacts(model, data, pieces, [pad], table, data.xpos[fruit])
    assert measurement.pad_contacts[0] == 2
    assert measurement.table_contacts == 2
    assert measurement.normal_n[0] > 0 and measurement.table_n > 0
    assert measurement.force_n[0, 1] < 0
    assert set(measurement.pad_geom_ids[0]) == set(pieces)
    only_one = summarize_contacts(model, data, pieces[:1], [pad], table, data.xpos[fruit])
    assert measurement.normal_n[0] > only_one.normal_n[0] > 0
    np.testing.assert_allclose(measurement.normal_n[0], 2 * only_one.normal_n[0])


def test_multipart_scope_restores_primary_id_after_existing_guard():
    class Original:
        def sample(self, phase):
            assert self.ball in (10, 12)
            assert 11 == self.ball
            assert 13 != self.ball
            raise RuntimeError("existing guard")

    class App(MultipartGraspMixin, Original):
        pass

    grasp = App.__new__(App)
    grasp.ball = 10
    grasp.fruit_geom_ids = (10, 11, 12)
    grasp._fruit_owner = _FruitCollisionIDs(frozenset(grasp.fruit_geom_ids))
    with pytest.raises(RuntimeError, match="existing guard"):
        grasp.sample("WRAP")
    assert type(grasp.ball) is int and grasp.ball == 10
