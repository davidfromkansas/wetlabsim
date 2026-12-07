"""Every digital scale in the library weighs what sits on its platform (MuJoCo touch sensor) and
shows it on its own screen (playground/readout.py, calibrated by playground/tools/calibrate_scales.py)."""
import mujoco
import pytest

from playground import catalog
from playground import readout as R
from playground import world as W

PLATFORM = sorted(k for k, v in catalog.READOUTS.items()
                  if v["sensor"] == "touch" and k != "uc_luggage_scale")   # the luggage scale weighs its hook


@pytest.mark.parametrize("item", PLATFORM)
def test_beaker_set_on_the_platform_shows_its_weight(item):
    spec = catalog.READOUTS[item]
    m0 = W.build([W.Placed("s", item, (0, 0, 0))], [])
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    site = m0.site("obj_s_pan")
    x, y, z = d0.site_xpos[site.id]
    top = z + site.size[2] - 0.03                      # the platform's surface
    placed = [W.Placed("s", item, (0, 0, 0)), W.Placed("k", "beaker_50", (x, y, top + 0.002))]
    m = W.build(placed, [])
    d = mujoco.MjData(m)
    ro = R.Readouts(m, placed)
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        ro.step(m, d)
    grams = catalog.meta("beaker_50")["mass"] * 1000
    shown = ro.reading("s") * (1000 if spec["unit"] == "kg" else 1)
    assert abs(shown - grams) < 0.02 * grams, (item, shown, grams)
    assert any(ro.bits[i] == "1" for i in range(len(ro.bits)))   # digits lit on the screen
