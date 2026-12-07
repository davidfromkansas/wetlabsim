"""Racks that come with tubes standing in them (Dec 2026): the tube rack with 15 ml or 50 ml tubes
and the 60-well rack with 1.5 ml tubes (AutoBio), and USDCraft's test-tube racks with glass test
tubes (tools/build_filled_racks.py). Every tube is its own loose part, starts upright in its
hole without touching the rack's walls, stays there, and a Franka can lift one out without
pulling its neighbours along."""
import mujoco
import numpy as np
import pytest

from playground import catalog, world as W

from test_lab_additions import _settle
from test_playground_grip import _grab, _lab, _step

ITEMS = {"rack_15ml_tubes": 6, "rack_50ml_tubes": 5, "rack60_microtubes": 12,
         "rack_two_tier_tubes": 12, "rack_wire_tubes": 10, "rack_compact_tubes": 5,
         **{f"{r}_tubes": 5 for r in catalog.RECOLOR}}


def _tubes(m, uid):
    """The tubes' bodies (each with its own free joint), not their caps."""
    return [b for b in range(m.nbody) if m.body(b).name.startswith(f"obj_{uid}__")
            and m.body_jntnum[b] and m.body(b).id not in _caps(m, uid)]


def _caps(m, uid):
    return {m.eq_obj1id[e] for e in range(m.neq) if m.eq(e).name.startswith(f"obj_{uid}__")}


@pytest.mark.parametrize("item,n", ITEMS.items())
def test_tubes_stand_upright_in_their_holes(item, n):
    m = W.build([W.Placed("r", item, (0, 0, 0))], [])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    tubes = _tubes(m, "r")
    assert len(tubes) == n
    assert min([d.contact[i].dist for i in range(d.ncon)] or [0]) > -0.0005, "starts overlapping"
    start = {b: d.xpos[b].copy() for b in tubes}
    for _ in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all()
    for b in tubes:
        assert d.xmat[b].reshape(3, 3)[2, 2] > np.cos(np.radians(5)), f"{m.body(b).name} tipped over"
        assert np.linalg.norm(d.xpos[b] - start[b]) < 0.003, f"{m.body(b).name} left its hole"
    assert min([d.contact[i].dist for i in range(d.ncon)] or [0]) > -0.001


# where to grip, from the tube's frame (an AutoBio tube's middle, a test tube's bottom: just under
# its cap, or a small one's rim), and which tube (by default the middle one in the item's list:
# the two-tier rack's are its 2nd row then its 4th, so one near the middle of the 2nd)
@pytest.mark.parametrize("item,lift_at,which", [
    ("rack_15ml_tubes", -0.01, None), ("rack_50ml_tubes", -0.01, None), ("rack60_microtubes", 0.012, None),
    ("rack_two_tier_tubes", 0.125, 2), ("rack_wire_tubes", 0.125, None), ("rack_compact_tubes", 0.09, None),
    *[(f"{r}_tubes", 0.09, None) for r in catalog.RECOLOR]])
def test_franka_lifts_one_tube_out(item, lift_at, which):
    sim, arm = _lab("franka", item, 0.0)
    _step(sim, 1.5)
    m, d = sim.m, sim.d
    tubes = _tubes(m, "t1")
    b = tubes[len(tubes) // 2 if which is None else which]
    p0 = d.xpos[b].copy()
    rest = {o: d.xpos[o].copy() for o in tubes if o != b}
    rack = m.body("obj_t1").id
    r0 = d.xpos[rack].copy()
    at = arm.to_base(p0 + [0, 0, lift_at])
    _grab(sim, arm, at, at[2])
    _step(sim, 1.0)
    assert d.xpos[b][2] - p0[2] > 0.1, "not lifted out"
    assert np.linalg.norm(d.xpos[rack] - r0) < 0.01, "the rack came along"
    for o, p in rest.items():
        assert np.linalg.norm(d.xpos[o] - p) < 0.005, f"{m.body(o).name} was pulled along"
