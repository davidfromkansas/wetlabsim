"""Conveyors that run (playground/conveyor.py): NVIDIA's belt conveyor with a scanner and the
roller conveyor carry what lies on them while physics plays, through MuJoCo's own moving-surface
feature (geom surfacevel), at the speed the user sets on the object card."""
import mujoco
import numpy as np
import pytest

from playground import catalog, conveyor as CV, scenegen as G, world as W
from playground.sim import PlaygroundSim

LANE_X = 0.195        # the middle of the scanning conveyor's lane, from its centre (m)


def _on(sim, item, x, y):
    spot = sim.support(item, x, y, 0.0)
    uid = sim.add(item, spot["pos"], 0.0)
    return sim.m.body(f"obj_{uid}").id


def _run(sim, seconds):
    mujoco.mj_step(sim.m, sim.d, int(seconds / sim.m.opt.timestep))


@pytest.mark.parametrize("speed", [0.2, -0.2])
def test_belt_conveyor_carries_a_crate_at_its_speed(speed):
    sim = PlaygroundSim(stations=[])
    sim.add("scan_conveyor", (0.0, 0.0, 0.0))
    c = sim.placed[0].uid
    assert sim.scene_info()["objects"][0]["speed"] == catalog.CONVEYORS["scan_conveyor"]
    # on the rollers before the scanner arch: it rides over them and onto the belt under the arch
    b = _on(sim, "load_carrier", LANE_X, -1.5 if speed > 0 else 1.5)
    sim.set_conveyor(c, speed)
    _run(sim, 0.5)
    y0 = float(sim.d.xpos[b][1])
    _run(sim, 4.0)
    dy = float(sim.d.xpos[b][1]) - y0
    assert abs(dy - 4.0 * speed) < 0.08                 # rides at the conveyor's speed, its way
    assert abs(float(sim.d.xpos[b][1])) < 0.75          # now on the belt, under the scanner
    assert abs(float(sim.d.xpos[b][0]) - LANE_X) < 0.03  # straight along the lane
    sim.stop_threads()


def test_stopped_conveyor_holds_still_and_turned_one_runs_its_own_way():
    sim = PlaygroundSim(stations=[])
    sim.add("scan_conveyor", (0.0, 0.0, 0.0), np.pi / 2)    # turned: it runs along -x
    c = sim.placed[0].uid
    sim.set_conveyor(c, 0.0)
    b = _on(sim, "load_carrier", 1.5, LANE_X)
    _run(sim, 1.0)
    p0 = sim.d.xpos[b].copy()
    _run(sim, 1.0)
    assert np.linalg.norm(sim.d.xpos[b] - p0) < 0.005
    sim.set_conveyor(c, 0.3)
    _run(sim, 1.0)
    assert sim.d.xpos[b][0] - p0[0] < -0.25 and abs(sim.d.xpos[b][1] - p0[1]) < 0.03
    sim.stop_threads()


def test_roller_conveyor_starts_stopped_and_runs_when_set():
    sim = PlaygroundSim(stations=[])
    sim.add("roller_conveyor", (0.0, 0.0, 0.0))
    c = sim.placed[0].uid
    assert CV.speed_of(sim.placed[0]) == 0.0           # the Factory scene stays as it was
    b = _on(sim, "lid_tote", 0.0, 0.0)
    _run(sim, 1.0)
    p0 = sim.d.xpos[b].copy()
    _run(sim, 1.0)
    assert np.linalg.norm(sim.d.xpos[b] - p0) < 0.005
    sim.set_conveyor(c, 0.25)
    _run(sim, 1.0)
    moved = sim.d.xpos[b] - p0
    assert 0.15 < np.linalg.norm(moved[:2]) < 0.3       # carried by its turning rollers
    sim.stop_threads()


def test_starting_a_conveyor_wakes_what_sleeps_on_it():
    """With MuJoCo's sleeping on (the Factory and Car scenes), a crate resting on a stopped belt
    goes to sleep; starting the belt wakes it (velocity -0.0, MuJoCo's way) and it rides off."""
    sim = PlaygroundSim(stations=[], settings=G.SLEEP)
    sim.add("scan_conveyor", (0.0, 0.0, 0.0))
    c = sim.placed[0].uid
    sim.set_conveyor(c, 0.0)
    b = _on(sim, "load_carrier", LANE_X, -1.5)
    _run(sim, 4.0)
    y0 = float(sim.d.xpos[b][1])
    sim.set_conveyor(c, 0.3)
    _run(sim, 1.0)
    assert float(sim.d.xpos[b][1]) - y0 > 0.2
    sim.stop_threads()


def test_speed_is_kept_clamped_and_only_for_conveyors():
    sim = PlaygroundSim(stations=[])
    sim.add("scan_conveyor", (0.0, 0.0, 0.0))
    uid = sim.add("load_carrier", (3.0, 0.0, 0.0))
    c = sim.placed[0].uid
    assert sim.set_conveyor(c, 5.0) == catalog.CONVEYOR_MAX_SPEED
    assert sim.set_conveyor(c, -0.1234) == -0.123
    with pytest.raises(Exception):
        sim.set_conveyor(uid, 0.2)
    sim.rebuild()                                       # an edit recompiles: the speed stays
    assert sim.placed[0].speed == -0.123
    assert np.abs(sim.m.geom_surfacevel).sum() > 0
    sim.stop_threads()
