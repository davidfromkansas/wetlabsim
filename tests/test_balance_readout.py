"""The analytical balance weighs (playground/readout.py): its pan's stop force, tared at the pan's
own weight, shown in grams on the balance's own screen, which the robot's cameras can see."""
import mujoco
import numpy as np

from playground import catalog
from playground import readout as R
from playground import world as W

PAN = (0.0, -0.0317)          # the pan's centre, from the balance's bottom centre (asset frame)


def _run(placed, sec=3.0, push=None):
    m = W.build(placed, [])
    d = mujoco.MjData(m)
    ro = R.Readouts(m, placed)
    for _ in range(int(sec / m.opt.timestep)):
        if push:
            push(m, d)
        mujoco.mj_step(m, d)
        ro.step(m, d)
    return m, d, ro


def _lit(m, ro):
    return [bool(np.allclose(m.geom_rgba[g], R.LIT)) for g in ro.items[0]["segs"]]


def test_empty_balance_reads_zero():
    m, d, ro = _run([W.Placed("b", "balance", (0, 0, 0))], 1.0)
    assert abs(ro.reading("b")) < 0.005
    assert R.text(ro.reading("b"), 6, 2, 220) == "   000"
    # "0.00": the last three digits and the decimal point lit, the first three dark
    lit = _lit(m, ro)
    zero = [c in R.GLYPHS["0"] for c in "abcdefg"]
    assert lit[:21] == [False] * 21 and lit[21:42] == zero * 3 and lit[42]


def test_beaker_on_the_pan_reads_its_weight():
    grams = catalog.meta("beaker_50")["mass"] * 1000
    m, d, ro = _run([W.Placed("b", "balance", (0, 0, 0)), W.Placed("k", "beaker_50", (*PAN, 0.2))])
    assert abs(ro.reading("b") - grams) < 0.01, (ro.reading("b"), grams)
    shown = R.text(ro.reading("b"), 6, 2, 220)
    assert shown == f"{grams:.2f}".replace(".", "").rjust(6)
    on = []
    for ch in shown:
        on += [c in R.GLYPHS[ch] for c in "abcdefg"]
    assert _lit(m, ro) == on + [True]
    assert ro.bits == "".join("1" if x else "0" for x in on + [True])


def test_pressing_down_reads_more():
    """Like a real load cell, a push on the beaker adds to the reading: 1 N is about 102 g."""
    grams = catalog.meta("beaker_50")["mass"] * 1000

    def push(m, d):
        d.xfrc_applied[m.body("obj_k").id] = [0, 0, -1.0 if d.time > 1.5 else 0.0, 0, 0, 0]
    m, d, ro = _run([W.Placed("b", "balance", (0, 0, 0)), W.Placed("k", "beaker_50", (*PAN, 0.2))], 3.0, push)
    assert abs(ro.reading("b") - grams - 1000 / abs(m.opt.gravity[2])) < 0.5


def test_screen_text():
    assert R.text(27.537, 6, 2, 220) == "  2754"
    assert R.text(-0.001, 6, 2, 220) == "   000"
    assert R.text(-70.29, 6, 2, 220) == " -7029"
    assert R.text(250.0, 6, 2, 220) == "  -OL-"


def test_robot_camera_sees_the_number():
    """The digits are geoms like any other: a camera's picture of the screen shows them."""
    m, d, ro = _run([W.Placed("b", "balance", (0, 0, 0)), W.Placed("k", "beaker_50", (*PAN, 0.2))], 2.0)
    r = mujoco.Renderer(m, 240, 320)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.03, 0.12, 0.13]
    cam.distance, cam.azimuth, cam.elevation = 0.2, -90, -40

    def shot():
        r.update_scene(d, cam)
        return r.render().astype(int)
    on = shot()
    for g in ro.items[0]["segs"]:
        m.geom_rgba[g] = R.DARK
    off = shot()
    r.close()
    assert (np.abs(on - off).max(axis=2) > 100).sum() > 200      # bright digits on the dark screen
