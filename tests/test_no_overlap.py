"""The user's moves and drops can't put one thing inside another (a robot's arm through a table,
a table into a fridge), with physics playing or not; and a camera right up against a surface
still sees that surface, not what is behind it."""
import mujoco
import numpy as np
import pytest

from playground import world as W
from playground.sim import PlaygroundSim, RobotError


@pytest.fixture
def sim():
    s = PlaygroundSim()
    s.paused = True
    return s


def test_robot_lowered_beside_its_table_cant_put_its_arm_through_it(sim):
    sim.place_robot("st1", x=-1.0, y=0.0, z=0.8)          # beside the table, arm above it: fine
    assert sim.robot_place("st1")["at"][2] == pytest.approx(0.8, abs=1e-3)
    with pytest.raises(RobotError, match="inside the table"):
        sim.place_robot("st1", x=-1.0, y=0.0, z=0.4)      # arm would sink into the table's side
    assert sim.robot_place("st1")["at"][2] == pytest.approx(0.8, abs=1e-3)   # left where it was
    assert not sim._sunk({("robot", "st1")})


def test_a_station_cant_be_pushed_into_furniture(sim):
    sim.add("refrigerator", (2.5, 0.0, 0.0), 0.0, check=True)
    with pytest.raises(RobotError, match="inside the refrigerator"):
        sim.move_station("st1", (1.6, 0.0), 0.0)
    assert sim.station("st1").pos == (0.0, 0.0)


def test_something_already_inside_can_still_move_out(sim):
    st = sim.station("st1")
    # put it into the table without the check (as an older saved scene might have it)
    sim._place_robot("st1", x=-1.0, y=0.0, z=0.4)
    deep = sim._sunk({("robot", "st1")})
    assert deep
    sim.place_robot("st1", x=-1.0, y=0.0, z=0.8)          # out again: allowed
    assert not sim._sunk({("robot", "st1")})
    assert st.robot_z == pytest.approx(0.8)


def test_cameras_see_from_half_a_centimetre_whatever_the_scene_size(sim):
    m, d = sim.m, sim.d
    assert m.vis.map.znear * m.stat.extent == pytest.approx(W.CAM_NEAR)
    top = sim.station("st1").top
    r = mujoco.Renderer(m, 60, 80)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.2, 0.2, top]
    cam.distance, cam.elevation, cam.azimuth = 0.06, -89.0, 0.0     # 6 cm over the table top
    r.update_scene(d, cam)
    r.enable_depth_rendering()
    depth = r.render()
    r.close()
    assert np.median(depth) == pytest.approx(0.06, abs=0.01)        # the table, not the floor under it
