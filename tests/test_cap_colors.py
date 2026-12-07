"""The capped tubes in five more cap colours: five per tube, each the same as its tube but for the
cap's colour, and each loads and rests in the playground."""
import json

import mujoco
import numpy as np
import pytest

from playground import catalog
from playground import world as W

VARIANTS = sorted(catalog.CAP_VARIANTS)


def test_five_new_cap_colours_per_capped_tube():
    for tube, own in catalog.CAPPED_TUBES.items():
        mine = [c for v, (t, c) in catalog.CAP_VARIANTS.items() if t == tube]
        assert len(mine) == 5 and own not in mine and len(set(mine)) == 5
    shown = {it["id"] for it in catalog.available()}
    assert set(VARIANTS) <= shown, "not built: python -m playground.tools.build_cap_colors"


@pytest.mark.parametrize("item", VARIANTS)
def test_only_the_cap_colour_changes(item):
    tube, colour = catalog.CAP_VARIANTS[item]
    a, b = catalog.meta(tube), catalog.meta(item)
    for k in ("mass", "size", "friction", "collision"):
        assert a.get(k) == b.get(k), k
    assert catalog.item(item)["hf"] == catalog.item(tube)["hf"]
    assert catalog.category(item, "") == catalog.category(tube, "")
    for ba, bb in zip(a["bodies"], b["bodies"], strict=True):
        rgba = [v["rgba"] for v in bb["visuals"]]
        if "cap" in bb["name"]:
            assert rgba == [catalog.CAP_COLORS[colour]] * len(rgba)
            ba = {**ba, "visuals": []}
            bb = {**bb, "visuals": []}
        assert json.dumps(ba, sort_keys=True) == json.dumps(bb, sort_keys=True)
        for f in [v["mesh"] for v in ba.get("visuals", [])] + [c["mesh"] for c in ba["collision_parts"]]:
            assert (catalog.ASSETS / tube / f).read_bytes() == (catalog.ASSETS / item / f).read_bytes()


@pytest.mark.parametrize("item", VARIANTS)
def test_rests_on_the_floor(item):
    m = W.build([W.Placed("a", item, (0, 0, 0.02))], [])
    d = mujoco.MjData(m)
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all()
    assert d.xpos[m.body("obj_a").id][2] > -0.01
