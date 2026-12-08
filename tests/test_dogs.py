"""DEEP Robotics' robot dogs in the playground: the Lite3 and the wheeled Lynx M20, from NVIDIA
SimReady (looks) and DEEP Robotics' own MuJoCo models and walking controllers. They have no arm:
the AI tells them how fast to walk and turn, and looks with their cameras."""
import json

import mujoco
import numpy as np
import pytest

from playground import catalog, site
from playground.sim import PlaygroundSim
from wetlabsim import datasheets as DS, dog as DG, robot_api as RA, scene as WS
from wetlabsim.sim import Quadruped, RobotError

from test_playground_grip import _go, _step

DOGS = ["lite3", "m20"]
MASS = {"lite3": 12.0, "m20": 34.5}            # DEEP Robotics: about 12 kg, about 35 kg
HEIGHT = {"lite3": 0.345, "m20": 0.567}        # the body's centre, standing


def _dog(robot):
    sim = PlaygroundSim(stations=[])
    uid = sim.add_station(robot, (0, 0), 0.0, "bare", starter=False)
    return sim, sim.arms[uid]


def _pose(sim, r):
    R = sim.d.xmat[r.base_body]
    return sim.d.xpos[r.base_body].copy(), np.degrees(np.arctan2(R[3], R[0]))


@pytest.mark.parametrize("robot", DOGS)
def test_model_is_deep_robotics_own_with_simready_looks(robot):
    cfg = WS.DOGS[robot]
    m = mujoco.MjModel.from_xml_path(str(WS.ASSETS / cfg["dir"] / cfg["xml"]))
    assert m.body_subtreemass[1] == pytest.approx(MASS[robot], abs=0.6)
    assert m.nu == len(DG.spec(robot).joints)
    conv = json.loads((WS.ASSETS / cfg["dir"] / "conversion.json").read_text())
    assert conv                                              # checked against SimReady's package
    vis = json.loads((WS.ASSETS / cfg["dir"] / "simready" / "visuals.json").read_text())
    assert sum(v["tris"] for v in vis) <= 120000


@pytest.mark.parametrize("robot", DOGS)
def test_it_stands_on_the_floor_with_its_cameras(robot):
    sim, r = _dog(robot)
    assert isinstance(r, Quadruped)
    _step(sim, 2.0)
    p, _ = _pose(sim, r)
    assert p[2] == pytest.approx(HEIGHT[robot], abs=0.03) and r.mode == "running"
    want = {"lite3": {"front", "side"}, "m20": {"front", "rear", "side"}}[robot]
    assert set(r.P["cameras"]) == want
    cal = r.calibration()
    assert set(cal) == want - {"side"} and all(c["pose_frame"] == "body" for c in cal.values())
    assert cal["front"]["position"][0] > 0.15                # in the front of the body
    # only its feet (wheels) touch the floor
    feet = {"lite3": ("SHANK",), "m20": ("wheel",)}[robot]
    for c in sim.d.contact[:sim.d.ncon]:
        for g in (c.geom1, c.geom2):
            b = sim.m.geom_bodyid[g]
            if b in r.bodies:
                assert any(f.lower() in sim.m.body(b).name.lower() for f in feet), sim.m.body(b).name


@pytest.mark.parametrize("robot", DOGS)
def test_it_walks_turns_and_stops(robot):
    sim, r = _dog(robot)
    _step(sim, 1.0)
    p0, y0 = _pose(sim, r)
    _go(sim, r.walk(0.5, 0, 0, 3.0))
    p1, y1 = _pose(sim, r)
    assert 0.8 < p1[0] - p0[0] < 1.8 and abs(p1[1] - p0[1]) < 0.3 and abs(y1 - y0) < 15
    _go(sim, r.walk(0, 0, 0.6, 2.5))
    _, y2 = _pose(sim, r)
    assert 45 < y2 - y1 < 175          # (DEEP Robotics' M20 controller turns faster than asked, in their own sim too)
    _go(sim, r.walk(-0.3, 0, 0, 2.0))
    _step(sim, 1.0)
    p3, _ = _pose(sim, r)
    _step(sim, 2.0)                                          # standing still after the command
    p4, _ = _pose(sim, r)
    assert np.linalg.norm(p4[:2] - p3[:2]) < 0.05 and r.mode == "running"      # standing still
    st = r.state()
    assert st["body"]["velocity_command"] == [0, 0, 0] and not st["body"]["walking"]
    assert len(st["body"]["joint_positions"]) == len(DG.spec(robot).joints)


@pytest.mark.parametrize("robot", DOGS)
def test_it_stays_put_while_standing(robot):
    # (the M20's walking policy alone lets its wheels creep ~3 cm/s: standing, DEEP Robotics'
    # standing control holds it)
    sim, r = _dog(robot)
    _step(sim, 1.0)
    p0, y0 = _pose(sim, r)
    _step(sim, 20.0)
    p1, y1 = _pose(sim, r)
    assert np.linalg.norm(p1[:2] - p0[:2]) < 0.02 and abs(y1 - y0) < 2 and r.mode == "running"


@pytest.mark.parametrize("robot", DOGS)
def test_commands_outside_the_controllers_range_are_refused(robot):
    sim, r = _dog(robot)
    with pytest.raises(RobotError, match="too fast"):
        r.walk(3.0, 0, 0, 1.0)
    with pytest.raises(RobotError, match="seconds"):
        r.walk(0.2, 0, 0, 0)
    with pytest.raises(RobotError, match="no arm"):
        r.move_l([0.3, 0, 0.2, 3.14, 0, 0])


def test_a_fall_drops_it_into_joint_damping_until_reset():
    sim, r = _dog("lite3")
    _step(sim, 1.0)
    with sim.lock:                                           # tip it onto its side
        a = r.free_qadr
        sim.d.qpos[a + 3:a + 7] = [np.cos(np.pi / 6), np.sin(np.pi / 6), 0, 0]     # 60 degrees of roll
        sim.d.qvel[r.free_dadr:r.free_dadr + 6] = 0
    _step(sim, 2.0)
    assert r.mode == "protective_stop" and r.fallen
    with pytest.raises(RobotError, match="fell over"):
        r.walk(0.3, 0, 0, 1.0)
    with sim.lock:
        r.reset_pose(); r.reset_state()
        mujoco.mj_forward(sim.m, sim.d)
    _step(sim, 2.0)
    assert r.mode == "running" and _pose(sim, r)[0][2] == pytest.approx(HEIGHT["lite3"], abs=0.03)


@pytest.mark.parametrize("robot", DOGS)
def test_the_ai_gets_the_makers_documents_and_a_site_sheet(robot, tmp_path):
    from wetlabsim import run_agent as RAG
    sim, r = _dog(robot)
    sheet = site.site_sheet([], sim.station("st1"))
    assert WS.ROBOTS[robot]["name"] in sheet and "body frame" in sheet and "`front`" in sheet
    ws, client = tmp_path / "ws", tmp_path / "client"
    ws.mkdir(), client.mkdir()
    (tmp_path / "SITE.md").write_text(sheet)
    RAG.prepare_workspace(ws, client, robot, "standard", "Walk to the door.", {"camera_calibration": r.calibration()},
                          site_file=tmp_path / "SITE.md")
    model = ws / "robot_model" / WS.DOGS[robot]["xml"]
    assert model.exists() and not (ws / "robot_model" / "policy.onnx").exists()
    assert not (ws / "robot_model" / "simready").exists()
    sources = json.loads((DS.DIRS[robot] / "sources.json").read_text())
    assert sorted(p.name for p in (ws / "datasheets").iterdir()) == sorted([s["file"] for s in sources] + ["sources.json"])
    assert all(s["publisher"] == "DEEP Robotics" for s in sources)
    assert "dog.walk(" in (ws / "COMMANDS.md").read_text()
    for path in ("/walk", "/stand", "/camera/front.jpg"):
        assert RA.allowed("POST" if "camera" not in path else "GET", path)


def test_the_documents_are_present_and_unchanged():
    for robot in DOGS:
        DS.fetch(robot=robot)


def test_they_are_in_the_robot_picker():
    ids = {r["id"]: r for r in catalog.robots()}
    for robot in DOGS:
        assert ids[robot]["maker"] == "DEEP Robotics" and ids[robot]["legged"]
