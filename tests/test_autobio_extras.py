"""The last AutoBio models added to the library (Dec 2026): the 50 ml tube without its cap, the
pipette with its moving buttons, and the Eppendorf 5910 Ri floor centrifuge. Each comes to rest,
the pipette's buttons stop at their end and spring back, the centrifuge's lid and rotor move,
the open tube stands in the tube rack, and a Franka can hold it."""
import mujoco
import numpy as np
import pytest

from playground import world as W

from test_lab_additions import _bodies, _settle
from test_playground_grip import _grab, _lab, _step

ITEMS = ["tube_50ml_open", "pipette_moving", "centrifuge_5910"]


def _run(m, d, sec, each=None):
    for _ in range(int(sec / m.opt.timestep)):
        if each:
            each()
        mujoco.mj_step(m, d)


@pytest.mark.parametrize("item", ITEMS)
def test_rests_on_the_floor(item):
    m, d = _settle([W.Placed("a", item, (0, 0, 0.02))], 3.0)
    assert np.isfinite(d.qpos).all()
    for b in _bodies(m, "a"):
        assert d.xpos[b][2] > -0.08, f"{m.body(b).name} fell through"


@pytest.mark.parametrize("joint,stop", [("pipette_button", 0.008), ("pipette_ejector", 0.0095)])
def test_pipette_button_stops_and_springs_back(joint, stop):
    """Pressed with 10 N it goes in as far as its stop (not past it), and comes back out."""
    m = W.build([W.Placed("p", "pipette_moving", (0, 0, 0))], [])
    m.opt.gravity[:] = 0
    d = mujoco.MjData(m)
    j = next(i for i in range(m.njnt) if m.joint(i).name.endswith(joint))
    q, b, body = m.jnt_qposadr[j], m.jnt_bodyid[j], m.body("obj_p").id

    def press():
        z = d.xmat[body].reshape(3, 3)[:, 2]
        d.xfrc_applied[b][:3], d.xfrc_applied[body][:3] = -10 * z, 10 * z

    _run(m, d, 0.5, press)
    assert -stop - 0.001 < d.qpos[q] < -stop + 0.001
    d.xfrc_applied[:] = 0
    _run(m, d, 0.5)
    assert d.qpos[q] > -0.001


def test_centrifuge_lid_and_rotor_move():
    m = W.build([W.Placed("c", "centrifuge_5910", (0, 0, 0))], [])
    d = mujoco.MjData(m)
    lid = m.jnt_qposadr[m.joint("obj_c__1_lid").id]
    _run(m, d, 2.0)
    assert abs(d.qpos[lid]) < 0.05                   # it starts open and its springs hold it there
    rotor = m.jnt_dofadr[m.joint("obj_c__2_rotor-body").id]
    d.qvel[rotor] = 3.0
    _run(m, d, 1.0)
    assert d.qvel[rotor] > 2.0                        # it spins freely


def test_open_tube_stands_in_the_rack():
    found = False
    for x in np.linspace(-0.09, 0.09, 19):
        for y in np.linspace(-0.035, 0.035, 5):
            m, d = _settle([W.Placed("r", "tube_rack", (0, 0, 0)),
                            W.Placed("t", "tube_50ml_open", (x, y, 0.064))], 1.5)
            t = m.body("obj_t").id
            if abs(d.xmat[t].reshape(3, 3)[2, 2]) > 0.9 and d.xpos[t][2] < 0.05:
                found = True
                break
        if found:
            break
    assert found


def test_franka_holds_the_open_tube_for_a_minute():
    sim, arm = _lab("franka", "tube_50ml_open", 0.0)
    _step(sim, 1.5)
    b = sim.m.body("obj_t1").id
    p0 = sim.d.xpos[b].copy()
    _grab(sim, arm, arm.to_base(p0), 0.08)
    tcp = lambda: sim.d.site_xpos[arm.tcp_site].copy()
    r0 = sim.d.xpos[b] - tcp()
    _step(sim, 60.0)
    assert sim.d.xpos[b][2] - p0[2] > 0.1, "dropped"
    assert np.linalg.norm(sim.d.xpos[b] - tcp() - r0) < 0.005
