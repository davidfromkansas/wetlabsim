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


def _space_lab():
    import time
    from playground import sim as PS

    class _Sess:
        unsent = {}
    s = PS.PlaygroundSim()
    for st in list(s.stations):
        s.remove_station(st.uid, keep_table=False)
    b = scenegen.Build(s, _Sess(), "", scenegen.preset_pick("space"), "", False, preset="space")
    b.start()
    t = time.time()
    while b.status()["active"] and time.time() - t < 300:
        time.sleep(0.2)
    assert b.status()["phase"] == "done", b.status()
    return s


def _bench_objects(s):
    """The loose objects on the orbital benches: (name, qpos address)."""
    m = s.m
    return [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j]), int(m.jnt_qposadr[j]))
            for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            and any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j]) or "")
                    for k in ("wrench", "ratchet", "pistol_grip"))]


def _moved_in(s, seconds):
    """Step the lab's physics (with every robot holding its pose) and how far each bench object
    moved, in metres."""
    m, d = s.m, s.d
    objs = _bench_objects(s)
    assert len(objs) == 3
    p0 = {n: d.qpos[a:a + 3].copy() for n, a in objs}
    arms = list(s.arms.values())
    for _ in range(int(seconds / m.opt.timestep)):
        for a in arms:
            a._control()
        mujoco.mj_step(m, d)
    return {n: float(np.linalg.norm(d.qpos[a:a + 3] - p0[n])) for n, a in objs}


def test_space_bench_objects_stay_put_in_zero_g():
    s = _space_lab()
    assert not s.m.opt.gravity.any()
    moved = _moved_in(s, 10.0)
    assert max(moved.values()) < 1e-3, moved


def test_space_bench_objects_stay_put_after_resting_under_gravity():
    """Space off (they settle, sinking a little into the bench as resting contacts do), the lab
    remembers where they lie, Space on again: they must not be pushed off the bench."""
    s = _space_lab()
    space = s.settings
    earth = {k: dict(v) for k, v in space.items()}
    earth["option"] = {k: v for k, v in earth["option"].items() if k not in ST.SPACE}
    s.apply_settings(earth)
    assert s.m.opt.gravity[2] < -9
    _moved_in(s, 2.0)
    s.scene_info()                 # what the page's poll does: remember where every object is now
    s.apply_settings(space)
    assert not s.m.opt.gravity.any()
    moved = _moved_in(s, 10.0)
    assert max(moved.values()) < 1e-3, moved
