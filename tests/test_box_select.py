"""Box select in the playground: copying or removing several objects at once."""
import numpy as np
import pytest

from playground.sim import PlaygroundSim, RobotError


@pytest.fixture(scope="module")
def lab():
    sim = PlaygroundSim(stations=[])
    uid = sim.add_station("franka", (0, 0), 0.0, "table")
    sim.placed = []
    sim.rebuild()
    return sim, sim.station(uid)


def _obj(sim, uid):
    return next(o for o in sim.scene_info()["objects"] if o["uid"] == uid)


def test_duplicate_keeps_layout_height_and_turn(lab):
    sim, st = lab
    a = sim.add("rubiks_cube", (st.pos[0] + 0.55, st.pos[1] - 0.15, st.top))
    b = sim.add("mug", (st.pos[0] + 0.55, st.pos[1] - 0.05, st.top))
    sim.orient(b, axis="z", degrees=45)
    before = {u: _obj(sim, u) for u in (a, b)}
    new = sim.duplicate_many([a, b])
    assert len(new) == 2 and set(new).isdisjoint({a, b})
    after = [_obj(sim, u) for u in new]
    # every copy rests at its original's height, turned the same way, and the pair keeps its spacing
    for o, u in zip(after, (a, b)):
        assert o["item"] == before[u]["item"]
        assert o["pos"][2] == pytest.approx(before[u]["pos"][2], abs=0.01)
        assert o["euler"][2] == pytest.approx(before[u]["euler"][2], abs=1)
    gap = [after[1]["mid"][i] - after[0]["mid"][i] for i in (0, 1)]
    orig = [before[b]["mid"][i] - before[a]["mid"][i] for i in (0, 1)]
    assert gap == pytest.approx(orig, abs=0.005)
    # the copies sit beside the originals, not on them
    assert max(abs(after[0]["mid"][i] - before[a]["mid"][i]) for i in (0, 1)) > 0.05
    sim.remove_many([a, b] + new)


def test_remove_many_in_one_go(lab):
    sim, st = lab
    uids = [sim.add("rubiks_cube", (st.pos[0] + 0.5, st.pos[1] + y, st.top)) for y in (-0.2, 0.0, 0.2)]
    ver = sim._model_ver
    assert sim.remove_many(uids[:2] + ["nope"]) == 2
    assert sim._model_ver == ver + 1                       # one rebuild, not one per object
    assert [o["uid"] for o in sim.scene_info()["objects"]] == [uids[2]]
    with pytest.raises(RobotError):
        sim.remove_many(["nope"])
    sim.remove_many([uids[2]])


def test_stations_go_with_their_tables_and_what_is_on_them():
    sim = PlaygroundSim(stations=[])
    a = sim.add_station("franka", (0, 0), 0.0, "table")
    sim.placed = []
    sim.rebuild()
    st = sim.station(a)
    on = sim.add("rubiks_cube", (st.pos[0] + 0.5, st.pos[1], st.top))
    loose = sim.add("rubiks_cube", (st.pos[0], st.pos[1] + 2.0, 0.0))
    info = next(r for r in sim.scene_info()["robots"] if r["id"] == a)
    assert info["table"]["top"] == pytest.approx(st.top) and len(info["table"]["half"]) == 2
    # the cube on the table is copied once, with its station; the loose one beside itself
    r = sim.edit_selection("duplicate", [on, loose], [a])
    assert len(r["stations"]) == 1 and len(r["objects"]) == 2     # the cube on the table and the loose one
    assert len(sim.stations) == 2 and len(sim.placed) == 4
    # remove the originals and the loose cube's copy; the cube on the copied table stays
    loose_copy = next(u for u in r["objects"] if _obj(sim, u)["pos"][2] < st.top / 2)
    r = sim.edit_selection("delete", [on, loose, loose_copy], [a])
    assert r["stations"] == [a] and len(r["objects"]) == 2
    assert [s.uid for s in sim.stations] != [a] and len(sim.stations) == 1 and len(sim.placed) == 1


def _bases(sim):
    return {r["id"]: r["base"] for r in sim.scene_info()["robots"]}


def test_group_copy_is_rigid_and_clear_of_the_rest():
    """A box over two robots (one moved off its table onto a stand, one with no table) and loose
    objects: the copy is the same group, every piece moved by one step, and clear of a station
    standing right beside it."""
    sim = PlaygroundSim(stations=[])
    a = sim.add_station("franka", (0, 0), 0.0, "table")
    sim.placed = []
    sim.rebuild()
    st = sim.station(a)
    sim.place_robot(a, x=st.pos[0] - 0.9, y=st.pos[1] + 0.3)          # off its table, on a steel stand
    sim.place_robot(a, heading=0.35)
    b = sim.add_station("ur5e", (st.pos[0] + 0.2, st.pos[1] - 1.3), 0.4, "bare")
    on = sim.add("rubiks_cube", (st.pos[0] + 0.3, st.pos[1] + 0.1, st.top))
    floor = sim.add("rubiks_cube", (st.pos[0] - 0.4, st.pos[1] - 0.9, 0.0))
    sim.orient(floor, axis="z", degrees=30)
    # a station right beside the group, where the old code put copies
    other = sim.add_station("franka", (st.pos[0] + 2.6, st.pos[1]), 0.0, "table", starter=False)
    sts0 = {u: (sim.station(u).pos, sim.station(u).yaw) for u in (a, b, other)}
    objs0 = {u: _obj(sim, u) for u in (on, floor)}
    base0 = _bases(sim)
    r = sim.edit_selection("duplicate", [on, floor], [a, b])
    assert len(r["stations"]) == 2 and len(r["objects"]) == 2
    na, nb = r["stations"]
    # one step for everything
    step = np.subtract(sim.station(na).pos, sts0[a][0])
    assert np.hypot(*step) > 0.5
    assert np.subtract(sim.station(nb).pos, sts0[b][0]) == pytest.approx(step, abs=1e-6)
    for u in (na, nb):
        assert sim.station(u).yaw == pytest.approx(sts0[{na: a, nb: b}[u]][1])
    assert sim.station(na).robot_at == st.robot_at and sim.station(na).robot_turn == st.robot_turn
    base1 = _bases(sim)
    for o, n in ((a, na), (b, nb)):
        assert np.subtract(base1[n][:2], base0[o][:2]) == pytest.approx(step, abs=0.005)
        assert base1[n][2] == pytest.approx(base0[o][2], abs=0.005)
    copies = {(o["item"], round(o["pos"][2], 2)): o for o in (_obj(sim, u) for u in r["objects"])}
    for u, o in objs0.items():
        c = copies[(o["item"], round(o["pos"][2], 2))]
        assert np.subtract(c["mid"][:2], o["mid"][:2]) == pytest.approx(step, abs=0.01)
        assert c["euler"][2] == pytest.approx(o["euler"][2], abs=1)
    # nothing else moved, and the copy is inside nothing
    for u in (a, b, other):
        assert sim.station(u).pos == sts0[u][0]
    keys = {("object", u) for u in r["objects"]} | {(k, u) for u in r["stations"] for k in ("robot", "table")}
    assert all(v <= 0.01 for v in sim._sunk(keys).values())
    for u in r["stations"]:
        assert not any(sim.station(other).claims(x, y) for x, y in sim.station(u).area_points())
