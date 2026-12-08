"""A one-arm robot's front camera (playground/world.py front_pose): a fixed MuJoCo camera behind
and above the robot that looks past it across its work area, like AutoBio's and DROID's fixed
"global" camera. It sees what the straight-down overhead camera can miss (an incubator at the
far end of the bench)."""
import math

import mujoco
import numpy as np
import pytest

from playground import libero as LB
from playground import site
from playground import world as W
from playground.sim import PlaygroundSim
from wetlabsim.robot_api import GET_PATHS


def _lab(starter=False):
    sim = PlaygroundSim(stations=[])
    uid = sim.add_station("franka", (0, 0), 0.0, "table", starter=starter)
    return sim, uid


def _cam_in_station(sim, st, name):
    """The camera's position and the way it looks, in the station's frame."""
    mujoco.mj_forward(sim.m, sim.d)
    cid = sim.m.camera(name).id
    p = sim.d.cam_xpos[cid]
    look = -sim.d.cam_xmat[cid].reshape(3, 3)[:, 2]          # a MuJoCo camera looks along its -z
    lx, ly = st.to_local(p[0], p[1])
    c, s = math.cos(st.yaw), math.sin(st.yaw)
    return (lx, ly, p[2]), (c * look[0] + s * look[1], -s * look[0] + c * look[1], look[2])


def test_one_arm_robot_has_a_front_camera():
    sim, uid = _lab()
    arm, st = sim.arms[uid], sim.station(uid)
    assert arm.P["cameras"]["front"] == st.prefix + "front"
    (x, y, z), (lx, ly, lz) = _cam_in_station(sim, st, st.prefix + "front")
    rx, ry = st.robot_xy
    assert x < rx - 0.2 and y > ry + 0.4                 # behind the robot, off to its left
    assert z > st.mount_z + 0.6                          # above its shoulder
    assert lx > 0.4 and lz < -0.3                        # looking ahead across the table, and down (more
    #                                                    steeply on the Franka, raised by David)
    cal = arm.calibration()
    assert cal["front"]["pose_frame"] == "base"
    assert sim._robot_info(st)["front_cam"] is True
    assert GET_PATHS.match("/camera/front.png") and GET_PATHS.match("/camera/front.rgbd.npz")


def test_front_camera_follows_the_robot_to_the_end_of_its_table():
    """A robot moved to the end of its table: its front camera looks along the table."""
    sim, uid = _lab()
    st = sim.station(uid)
    _, sy = st.footprint()
    x, y, _ = st.to_world(0.0, sy / 2 + 0.25)
    sim.place_robot(uid, x, y, heading=st.yaw - math.pi / 2)
    st = sim.station(uid)
    (cx, cy, _), (lx, ly, _) = _cam_in_station(sim, st, st.prefix + "front")
    assert cy > st.robot_xy[1] + 0.2                     # behind it, further off the table's end
    assert ly < -0.5                                      # looking back along the table


def test_front_camera_sees_an_incubator_the_overhead_misses():
    """David's set-up: the robot at one end of the bench, an incubator at the other. The front
    camera sees the incubator; the overhead camera, looking down by the robot, doesn't."""
    sim, uid = _lab()
    st = sim.station(uid)
    _, sy = st.footprint()
    x, y, _ = st.to_world(0.0, sy / 2 + 0.25)
    sim.place_robot(uid, x, y, heading=st.yaw - math.pi / 2)
    st = sim.station(uid)
    ix, iy, _ = st.to_world(0.0, -sy / 2 + 0.35)
    sim.placed.append(W.Placed("inc1", "lab_incubator", (ix, iy, st.top + 0.001), 0.0))
    sim.rebuild()
    m, d = sim.m, sim.d
    mujoco.mj_forward(m, d)
    inc = {b for b in range(m.nbody) if (m.body(b).name or "").startswith("obj_inc1")}
    assert inc
    seen = {}
    with mujoco.Renderer(m, 240, 320) as r:
        r.enable_segmentation_rendering()
        for cam in ("front", "overhead"):
            r.update_scene(d, camera=sim.arms[uid].P["cameras"][cam])
            seg = r.render()
            geoms = seg[..., 0][seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]
            seen[cam] = int(np.isin(m.geom_bodyid[geoms], list(inc)).sum())
    assert seen["front"] > 0.02 * 240 * 320, seen        # in plain view
    assert seen["overhead"] < seen["front"], seen


def test_right_camera_mirrors_the_front_one():
    """The robots David picked (world.TWO_SIDE_CAMS) also get a "right" camera: the front one's
    mirror image on the robot's right, at the heights he set."""
    sim, uid = _lab()
    arm, st = sim.arms[uid], sim.station(uid)
    assert arm.P["cameras"]["right"] == st.prefix + "right"
    (fx, fy, fz), _ = _cam_in_station(sim, st, st.prefix + "front")
    (rx_, ry_, rz), (lx, _, lz) = _cam_in_station(sim, st, st.prefix + "right")
    ry = st.robot_xy[1]
    assert abs(rx_ - fx) < 1e-6 and abs((ry_ - ry) + (fy - ry)) < 1e-6      # mirror image
    assert abs(fz - (st.mount_z + 1.213)) < 1e-3 and abs(rz - (st.mount_z + 1.258)) < 1e-3
    assert lx > 0.4 and lz < -0.3
    assert sim._robot_info(st)["side_cams"] == ["front", "right"]
    assert "`right`" in site.site_sheet([], st) and "Four RGB-D cameras" in site.site_sheet([], st)
    assert GET_PATHS.match("/camera/right.png")
    sim2 = PlaygroundSim(stations=[])
    u2 = sim2.add_station("arx_l5", (0, 0), 0.0, "table", starter=False)
    assert "right" not in sim2.arms[u2].P["cameras"] and "front" in sim2.arms[u2].P["cameras"]


def test_libero_room_keeps_its_own_two_cameras():
    sim = PlaygroundSim(stations=[])
    uid = sim.add_station("franka", (0, 0), 0.0, "libero", task=LB.tasks()[0].id)
    assert not {"front", "right"} & set(sim.arms[uid].P["cameras"])


@pytest.mark.parametrize("robot,kind", [("franka", "table"), ("franka", "bare"), ("ur10e", "table"),
                                        ("arx_l5", "table"), ("lite3", "bare")])
def test_site_sheet_lists_exactly_the_robots_cameras(robot, kind):
    """The AI's site sheet names (and counts) exactly the cameras its robot has: no camera it can't
    use, none it isn't told about ("side" is the audience's)."""
    import re
    sim = PlaygroundSim(stations=[W.Station("st1", robot, (0.0, 0.0), 0.0, "R", kind)])
    st = sim.stations[0]
    cams = {k for k in sim.arms["st1"].P["cameras"] if k != "side"}
    text = site.site_sheet([], st)
    sec = text[text.index("## Cameras"):]
    sec = sec[:sec.index("\n## ", 5)]
    assert set(re.findall(r"^- `(\w+)`:", sec, flags=re.M)) == cams
    n = ["One", "Two", "Three", "Four", "Five"].index(re.search(r"\b(One|Two|Three|Four|Five) (?:RGB-D )?cameras?", sec).group(1)) + 1
    assert n == len(cams)
