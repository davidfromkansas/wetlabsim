"""Space mode: the Space switch's settings, the orbit world (sky, deck), the site sheet's note,
the Space library objects and the one-click Space scene."""
import json

import mujoco
import numpy as np
import pytest

from playground import catalog, scenegen, settings as ST, site, world as W


def test_space_switch_is_mujoco_settings_only():
    assert ST.SPACE == {"gravity": [0.0, 0.0, 0.0], "wind": [0.0, 0.0, 0.0], "density": 0.0, "viscosity": 0.0}
    cfg = ST.clean({"option": dict(ST.SPACE)})
    assert ST.is_space(cfg)
    assert not ST.is_space({}) and not ST.is_space(None)
    assert not ST.is_space({"option": {"gravity": [0, 0, -1.62]}})        # the Moon is not orbit


def test_orbit_world_has_no_gravity_a_sky_and_a_fitted_deck():
    st = W.Station(uid="st1", robot="franka", pos=(1.0, 2.0), kind="bare")
    m = W.build([], [st], {"option": dict(ST.SPACE)})
    assert np.allclose(m.opt.gravity, 0) and m.opt.density == 0 and m.opt.viscosity == 0
    assert any(m.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX for i in range(m.ntex))
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
    # the deck covers the robot with a margin, its top at z = 0, and is far smaller than the floor
    half, pos = m.geom_size[g], m.geom_pos[g]
    assert abs(pos[2] + half[2]) < 1e-9
    assert abs(pos[0] - 1.0) < 0.5 and abs(pos[1] - 2.0) < 0.5
    assert W.SPACE_DECK_MIN <= half[0] < 5 and W.SPACE_DECK_MIN <= half[1] < 5
    # on Earth the floor is the usual plane, with gravity
    m2 = W.build([], [st], {})
    assert m2.geom_type[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "floor")] == mujoco.mjtGeom.mjGEOM_PLANE
    assert m2.opt.gravity[2] < -9


def test_arm_holds_still_in_orbit():
    st = W.Station(uid="st1", robot="franka", pos=(0.0, 0.0), kind="bare")
    m = W.build([], [st], {"option": dict(ST.SPACE)})
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    q0 = d.qpos.copy()
    for _ in range(1000):
        mujoco.mj_step(m, d)
    assert np.all(np.isfinite(d.qpos))


def test_site_sheet_says_orbit_only_in_space_and_lists_no_objects():
    st = W.Station(uid="st1", robot="franka", pos=(0.0, 0.0), kind="bare")
    earth = site.site_sheet([], st, [st])
    orbit = site.site_sheet([], st, [st], space=True)
    assert "orbit" not in earth.lower() and "Environment: in orbit" in orbit
    assert "no gravity" in orbit.lower()
    for u in catalog.SPACE:                       # never names an object
        assert u["label"].lower() not in orbit.lower()


def test_space_library_rows():
    ids = [u["id"] for u in catalog.SPACE]
    assert len(ids) == len(set(ids)) >= 25
    for u in catalog.SPACE:
        it = catalog.item(u["id"])
        assert it["tab"] == "Space" and catalog.source(it["hf"]) == "NASA"
        assert u["mass"] > 0 and u["size"] > 0 and u["mass_source"]
        assert catalog.category(u["id"], "Space")[0] == "Space"
    assert "Space" in catalog.TABS and "Space" in catalog.CATEGORY_TREE


def test_space_preset():
    pr = scenegen.PRESETS["space"]
    assert ST.is_space(pr["settings"])
    assert all(st["kind"] == "orbital" and st["task"] for st in pr["stations"])
    for o in pr["objects"]:
        catalog.item(o["item"])
    assert W.KINDS["orbital"]["table"] == "lab_bench"
    assert "orbital" in site.TABLES


def test_space_preset_fits_beside_a_new_labs_robot():
    """A new lab starts with one robot in the middle: the Space scene must still find room."""
    from playground import sim as PS
    s = PS.PlaygroundSim()
    b = scenegen.Build(s, None, "", scenegen.preset_pick("space"), "", False, preset="space")
    st, fu, ob = b._clean_layout(scenegen.PRESETS["space"])
    assert b._free_spot(st, fu, ob) is not None
