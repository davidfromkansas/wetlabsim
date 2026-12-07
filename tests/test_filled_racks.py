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
from test_playground_grip import _go, _grab, _lab, _step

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


def _box(m, d, bodies):
    """The world box around the bodies' collision shapes."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g]):
            R = d.geom_xmat[g].reshape(3, 3)
            c, e = d.geom_xpos[g] + R @ m.geom_aabb[g][:3], np.abs(R) @ m.geom_aabb[g][3:]
            lo, hi = np.minimum(lo, c - e), np.maximum(hi, c + e)
    return lo, hi


def _ur5e_grip(item, at, yaw):
    """A UR5e's 2F-85 lowered with its fingers' bottoms at `at` (world), the fingers closing along
    world y (yaw 0) or x (yaw pi/2), closed at full force and lifted 15 cm: the rack's rise (m)."""
    sim, arm = _lab("ur5e", item)
    _step(sim, 1.0)
    m, d = sim.m, sim.d
    rack = m.body("obj_t1").id
    r0 = d.xpos[rack][2]
    fingers = {b for b in range(m.nbody) if m.body(b).name.endswith(("_pad", "_follower"))}
    drop = d.site_xpos[arm.tcp_site][2] - _box(m, d, fingers)[0][2]
    pb = arm.to_base(np.array([at[0], at[1], at[2] + drop]))
    pose = lambda z: [pb[0], pb[1], z, np.pi * np.cos(yaw / 2), np.pi * np.sin(yaw / 2), 0]   # pointing down
    arm.gripper_move(0)
    _step(sim, 0.5)
    _go(sim, arm.move_l(pose(pb[2] + 0.1), 0.3))
    _go(sim, arm.move_l(pose(pb[2]), 0.03))
    arm.gripper_move(255, 255, 255)
    _step(sim, 1.5)
    _go(sim, arm.move_l(pose(pb[2] + 0.15), 0.15))
    _step(sim, 0.3)
    return d.xpos[rack][2] - r0


@pytest.mark.parametrize("item", ["rack_compact_tubes", "rack_compact_blue_tubes"])
def test_one_finger_on_the_end_does_not_lift_the_rack(item):
    """Seen live (Dec 2026): a 2F-85 closing along the rack, one finger beyond its end, the other
    on the first tube's protruding top, lifted the rack. The light glass tube sank 5-6 mm into its
    hole's wall (MuJoCo's soft contacts scale with the bodies' mass) and leaned 7 degrees, tipping
    the rack's end up into the outer finger. The tubes' thin-wall contacts (stiff solimp, and by
    priority their own) keep that under 0.5 mm: the tube can't lean, and nothing is pinched."""
    sim, _ = _lab("ur5e", item)
    _step(sim, 1.0)
    lo, hi = _box(sim.m, sim.d, {sim.m.body("obj_t1").id})     # the rack's own shapes, not its tubes
    rise = _ur5e_grip(item, (lo[0] - 0.018, (lo[1] + hi[1]) / 2, hi[2] + 0.003), np.pi / 2)
    assert rise < 0.005, f"the rack came up {rise * 1000:.0f} mm"


def test_two_fingers_on_the_top_bar_lift_the_rack():
    """Gripped properly, across its top bar beside the first hole, the rack comes up."""
    sim, _ = _lab("ur5e", "rack_compact_tubes")
    _step(sim, 1.0)
    lo, hi = _box(sim.m, sim.d, {sim.m.body("obj_t1").id})
    rise = _ur5e_grip("rack_compact_tubes", (lo[0] + 0.011, (lo[1] + hi[1]) / 2, hi[2] - 0.005), 0.0)
    assert rise > 0.1, f"the rack came up only {rise * 1000:.0f} mm"
