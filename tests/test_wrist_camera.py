"""Every single arm's wrist camera that we mount (not a maker's own built-in camera, not a vacuum
tool's) is a RealSense D405 aimed at the fingertips: whatever the hand closes on sits in the middle
of the picture, with the hand itself filling little of it."""
import mujoco
import numpy as np
import pytest

from playground.sim import PlaygroundSim
from wetlabsim import menagerie_arms as MA
from wetlabsim import scene as WS

OWN_CAMERA = {r for r, A in MA.ARMS.items() if A.get("camera")}     # the maker's own camera
ARMS = ["franka", "ur5e", "piper"] + [r for r in MA.ARMS if r not in OWN_CAMERA]


def _arm(robot):
    sim = PlaygroundSim(stations=[])
    uid = sim.add_station(robot, (0, 0), 0.0, "table")
    st = sim.station(uid)
    mujoco.mj_forward(sim.m, sim.d)
    return sim, sim.arms[uid], st


@pytest.mark.parametrize("robot", ARMS)
def test_wrist_camera_aims_at_the_fingertips(robot):
    sim, arm, st = _arm(robot)
    m, d = sim.m, sim.d
    cid = next(i for i in range(m.ncam) if m.camera(i).name.startswith(st.prefix) and "wrist" in m.camera(i).name)
    assert m.cam_fovy[cid] == pytest.approx(WS.D405_FOVY)
    tip = d.site_xpos[arm.tcp_site] + d.site_xmat[arm.tcp_site].reshape(3, 3)[:, 2] * WS.WRIST_AIM
    c, look = d.cam_xpos[cid], -d.cam_xmat[cid].reshape(3, 3)[:, 2]
    v = tip - c
    assert np.linalg.norm(v - (v @ look) * look) < 0.005      # the optical axis passes the fingertips
    assert 0.06 <= np.linalg.norm(v) <= 0.2                     # about the D405's 7 cm minimum range
    # the robot fills at most a third of the picture
    r = mujoco.Renderer(m, 120, 160)
    r.enable_segmentation_rendering()
    r.update_scene(d, cid)
    seg = r.render()[..., 0]
    r.close()
    mine = np.array([m.body(m.geom_bodyid[g]).name.startswith(st.prefix) for g in range(m.ngeom)] + [False])
    assert mine[np.where(seg >= 0, seg, m.ngeom)].mean() < 0.36
