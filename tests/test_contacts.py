"""Contacts the package's Warp model makes, against C MuJoCo's on the same
model and pose (the oracle).

Contracts, from C MuJoCo 4.2's collision driver:
- every <pair> entry is collided, so a geom pair declared twice makes two
  contacts (the Adroit models declare C_rfdistal against C_lfdistal twice);
- two boxes collide through C's box-box primitive, which clips the faces and
  makes up to 8 contacts (the Adroit palm boxes pressed into the table).
A Warp model that breaks either makes fewer contacts than C and moves the
hand differently."""

import jax
import mujoco
import numpy as np
import pytest
from mujoco import mjx

from adroithand_mjx.base import collide_boxes_as_c, collide_repeated_pairs

# Two capsules crossing at right angles, 5 mm into each other, with contype 0
# so that only the explicit pairs collide.
CROSSING_CAPSULES = """
<mujoco>
  <worldbody>
    <geom name="a" type="capsule" size="0.02 0.1" euler="0 90 0" contype="0" conaffinity="0"/>
    <body pos="0 0 0.035">
      <freejoint/>
      <geom name="b" type="capsule" size="0.02 0.1" euler="90 0 0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="a" geom2="b"/>
    <pair geom1="a" geom2="b"/>
  </contact>
</mujoco>
"""

# A small box tilted 10 degrees and pushed 4.5 cm deep into a slab, like a
# palm box pressed into the table: C clips the faces into 4 contacts.
TILTED_BOX_IN_SLAB = """
<mujoco>
  <worldbody>
    <geom type="box" size="0.2 0.2 0.05"/>
    <body pos="0 0 0.045" euler="10 0 15">
      <freejoint/>
      <geom type="box" size="0.05 0.04 0.01"/>
    </body>
  </worldbody>
</mujoco>
"""


def c_and_warp_distances(xml, *fixes):
    mj_model = mujoco.MjModel.from_xml_string(xml)
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)
    model = mjx.put_model(mj_model, impl="warp")
    for fix in fixes:
        model = fix(mj_model, model)
    data = mjx.make_data(mj_model, impl="warp", naconmax=16, njmax=64)
    warp = jax.jit(mjx.forward)(model, data)._impl
    count = int(np.asarray(warp.nacon).ravel()[0])
    return (
        np.sort(mj_data.contact.dist[: mj_data.ncon]),
        np.sort(np.asarray(warp.contact__dist)[:count]),
    )


@pytest.mark.medium
def test_a_pair_declared_twice_makes_two_contacts_as_in_c():
    c, warp = c_and_warp_distances(CROSSING_CAPSULES, collide_repeated_pairs)
    assert len(c) == 2
    assert len(warp) == len(c)
    # A 5 mm overlap in float32: within a few ulps of 0.005.
    np.testing.assert_allclose(warp, c, atol=1e-6)


@pytest.mark.medium
def test_boxes_make_the_contacts_of_c_box_box_primitive():
    c, warp = c_and_warp_distances(TILTED_BOX_IN_SLAB, collide_boxes_as_c)
    assert len(c) == 4
    assert len(warp) == len(c)
    # Depths up to 2.4 cm in float32: within a few ulps.
    np.testing.assert_allclose(warp, c, atol=1e-6)
