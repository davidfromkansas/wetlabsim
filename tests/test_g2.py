"""AgiBot's G2 wheeled humanoid in the playground: AgiBot's SimReady package on the floor at its
table. Nothing balances it: the AI drives the four steered wheels, the body, the head and each
arm itself."""
import json

import mujoco
import numpy as np
import pytest

from playground import site, world as W
from playground.sim import PlaygroundSim
from wetlabsim import robot_api as RA, scene as WS
from wetlabsim.sim import Arm, Mobile, RobotError

from test_playground_grip import _go, _step


def _lab(item=None, side="left", kind="wetlab"):
    sim = PlaygroundSim(stations=[])
    uid = sim.add_station("g2", (0, 0), 0.0, kind, starter=False)
    st = sim.station(uid)
    if item:   # 13 cm past the table's near edge, in front of one gripper
        x, y, _ = st.to_world(-st.footprint()[0] / 2 + 0.13, 0.22 if side == "left" else -0.22)
        sim.placed = [W.Placed("t1", item, (x, y, st.top + 0.002), 0.0)]
        sim.rebuild()
    return sim, sim.arms[uid]


def _yaw(sim, r):
    w, x, y, z = sim.d.xquat[r.base_body]
    return 2 * np.arctan2(z, w)


def test_model_is_agibots_package():
    m = mujoco.MjModel.from_xml_path(str(WS.ASSETS / "agibot_g2" / "agibot_g2.xml"))
    assert m.body_subtreemass[1] == pytest.approx(163.5, abs=1)       # the package's link masses
    assert m.nu == 24                    # 5 body, 3 head, 2 x 7 arm, 2 grippers (the package's drives)
    assert m.neq == 14                   # each OmniPicker's 7 followers
    for j in WS.G2_TORSO + WS.G2_HEAD + WS.G2_ARM["left"] + [s for s, _, _ in WS.G2_WHEELS]:
        assert m.joint(j).id >= 0
    conv = json.loads((WS.ASSETS / "agibot_g2" / "conversion.json").read_text())
    assert conv["self_collision"] is False and conv["colliders_switched_off"]


def test_one_robot_two_arms_three_cameras_and_sensors():
    sim, r = _lab()
    assert isinstance(r, Mobile) and r.swerve and set(r.sides) == {"left", "right"}
    assert all(type(a) is Arm and a.n_arm == 7 and a.has_ft for a in r.sides.values())
    assert set(r.P["cameras"]) == {"head", "left_wrist", "right_wrist", "side"}
    st = r.state()
    assert set(st["body"]) >= {"torso", "head", "wheels", "odometry", "driving"}
    assert len(st["body"]["wheels"]["steering_angles"]) == 4
    assert len(st["left"]["tcp_force"]) == 6
    cal = r.calibration()
    assert cal["left"]["wrist"]["pose_frame"] == "tcp" and cal["right"]["head"]["pose_frame"] == "base"


@pytest.mark.parametrize("kind", ["wetlab", "table"])
def test_stands_still_at_its_table_in_the_ready_pose(kind):
    sim, r = _lab(kind=kind)
    p0 = sim.d.xpos[r.base_body].copy()
    _step(sim, 3.0)
    assert np.linalg.norm(sim.d.xpos[r.base_body] - p0) < 0.005
    assert r.mode == "running"
    top = sim.station("st1").top
    for a in r.sides.values():
        assert np.max(np.abs(sim.d.qpos[a.arm_qadr] - a.ready_q)) < 0.02
        assert a.to_world(np.array(a.state()["tcp_pose"][:3]))[2] > top + 0.05   # the grippers clear the table
    own = r.bodies
    for c in sim.d.contact[:sim.d.ncon]:                            # only the wheels touch
        for b in (sim.m.geom_bodyid[c.geom1], sim.m.geom_bodyid[c.geom2]):
            if b in own:
                assert "wheel" in sim.m.body(b).name


def test_drives_sideways_turns_and_counts_odometry():
    sim, r = _lab(kind="bare")
    _step(sim, 0.5)
    p0 = sim.d.xpos[r.base_body].copy()
    _go(sim, r.drive(-0.3, 0, 2.0))
    dx = sim.d.xpos[r.base_body][0] - p0[0]
    assert -0.62 < dx < -0.5                                        # ramps up at the wheels' limit
    assert r.odom[0] == pytest.approx(dx, abs=0.02)
    p1 = sim.d.xpos[r.base_body].copy()
    _go(sim, r.drive(0, 0, 2.0, vy=0.3))                           # crab steering: sideways
    d = sim.d.xpos[r.base_body] - p1
    assert 0.45 < d[1] < 0.62 and abs(d[0]) < 0.05
    assert abs(_yaw(sim, r)) < 0.02
    _go(sim, r.drive(0, 0.5, 2.0))                                 # on the spot
    assert 0.75 < _yaw(sim, r) < 1.05
    assert np.linalg.norm(sim.d.xpos[r.base_body][:2] - (p1[:2] + d[:2])) < 0.03
    with pytest.raises(RobotError, match="too fast"):
        r.drive(1.5, 1.0, 1.0)


def test_body_and_head_move_within_their_limits():
    sim, r = _lab(kind="bare")
    a = r.sides["left"]
    z0 = a.state()["tcp_pose"][2]
    crouch = np.array([-0.4, 0.8, -0.4, 0, 0])
    _go(sim, r.torso_move(crouch))
    _step(sim, 1.0)
    assert np.allclose(sim.d.qpos[r.torso.qadr], crouch, atol=0.02)
    assert a.state()["tcp_pose"][2] < z0 - 0.04                    # the chest went down with the knee
    _go(sim, r.head_move([0.3, 0.0, 0.2]))
    assert np.allclose(sim.d.qpos[r.head.qadr], [0.3, 0.0, 0.2], atol=0.02)
    with pytest.raises(RobotError, match="limits"):
        r.head_move([1.0, 0, 0])
    with pytest.raises(RobotError, match="5 joints"):
        r.torso_move([0, 0])


@pytest.mark.parametrize("side,kind", [("left", "wetlab"), ("right", "table")])
def test_picks_up_a_vial(side, kind):
    sim, r = _lab("glass_vial", side, kind)
    A = r.sides[side]
    _step(sim, 1.0)
    b = sim.m.body("obj_t1").id
    p0 = sim.d.xpos[b].copy()
    pb = A.to_base(sim.d.xipos[b])
    rot = list(A.state()["tcp_pose"][3:])                           # fingers down, as at the start
    P = lambda x, y, z: [x, y, z, *rot]
    _go(sim, A.move_j_ik(P(pb[0], pb[1], pb[2] + 0.12), 1.0))
    _go(sim, A.move_l(P(pb[0], pb[1], pb[2]), 0.1))
    A.gripper_move(255, 255, 255)
    _step(sim, 1.5)
    assert A.gripper_status()["object_detected"]
    up = np.array(A.state()["tcp_pose"])
    up[2] += 0.12
    _go(sim, A.move_l(up, 0.1))
    _step(sim, 2.0)
    assert sim.d.xpos[b][2] - p0[2] > 0.1, "dropped"
    assert r.mode == "running"


def test_gripper_force_setting_squeezes_less():
    forces = []
    for f in (255, 0):
        sim, r = _lab("glass_vial", "left", "table")
        A = r.sides["left"]
        _step(sim, 1.0)
        b = sim.m.body("obj_t1").id
        pb = A.to_base(sim.d.xipos[b])
        rot = list(A.state()["tcp_pose"][3:])
        _go(sim, A.move_j_ik([pb[0], pb[1], pb[2] + 0.1, *rot], 1.0))
        _go(sim, A.move_l([pb[0], pb[1], pb[2], *rot], 0.1))
        A.gripper_move(255, 255, f)
        _step(sim, 1.5)
        tot, fr = 0.0, np.zeros(6)
        for i, c in enumerate(sim.d.contact[:sim.d.ncon]):
            if b in (sim.m.geom_bodyid[c.geom1], sim.m.geom_bodyid[c.geom2]):
                mujoco.mj_contactForce(sim.m, sim.d, i, fr)
                tot += abs(fr[0])
        forces.append(tot)
    assert forces[1] < 0.5 * forces[0]


def test_site_sheet_and_robot_api():
    sim, r = _lab()
    text = site.site_sheet([], sim.station("st1"))
    assert "AgiBot G2" in text and "base frame" in text and "`head`" in text and "steered wheels" in text
    for path in ("/drive", "/torso", "/head", "/left/move_l", "/right/gripper"):
        assert RA.allowed("POST", path)
