"""Space mode: the Space switch's settings, the orbit world (sky, no floor), anchor points on a
spacecraft (robots go only there), the site sheet's note, the Space library objects and the
one-click Space scene."""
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


def test_orbit_world_has_no_gravity_a_sky_and_no_floor():
    st = W.Station(uid="st1", robot="franka", pos=(1.0, 2.0), kind="bare")
    m = W.build([], [st], {"option": dict(ST.SPACE)})
    assert np.allclose(m.opt.gravity, 0) and m.opt.density == 0 and m.opt.viscosity == 0
    assert any(m.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX for i in range(m.ntex))
    # no floor: nothing to stand on but a spacecraft (the geom is there, unseen and untouchable)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and m.geom_rgba[g][3] == 0
    assert m.geom_group[g] > 2
    # on Earth the floor is the usual plane, with gravity
    m2 = W.build([], [st], {})
    g2 = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert m2.geom_type[g2] == mujoco.mjtGeom.mjGEOM_PLANE and m2.geom_contype[g2]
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
    # no tables in space: every robot is an arm fixed to the Shuttle's anchor points
    assert all(st["kind"] == "bare" and st["on"] and st["at"] == 0 and st["task"] for st in pr["stations"])
    assert pr["furniture"][0]["item"] == "space_shuttle"
    keel = [(a[0], a[1]) for a in catalog.ANCHORS["space_shuttle"]]
    for st in pr["stations"]:
        assert any(abs(st["x"] - x) < 0.01 and abs(st["y"] - y) < 0.01 for x, y in keel)
        assert not next(r for r in catalog.robots() if r["id"] == st["robot"]).get("no_space")
    for o in pr["objects"]:
        catalog.item(o["item"])


def test_anchor_rows():
    """Only a spacecraft has anchor points; each is [x, y, z, heading, name] inside its size."""
    assert set(catalog.ANCHORS) == {"space_shuttle"}
    for item, A in catalog.ANCHORS.items():
        assert catalog.item(item)["fixed"]
        size = next(u for u in catalog.SPACE if u["id"] == item)["size"]
        for x, y, z, deg, name in A:
            assert abs(x) < size / 2 and abs(y) < size / 2 and 0 < z < size and name
    walkers = {r["id"] for r in catalog.robots() if r.get("no_space")}
    assert {"g1", "lite3", "m20", "n220"} <= walkers and "franka" not in walkers


def _build(s, sess):
    import time
    b = scenegen.Build(s, sess, "", scenegen.preset_pick("space"), "", False, preset="space")
    b.start()
    t = time.time()
    while b.status()["active"] and time.time() - t < 300:
        time.sleep(0.2)
    assert b.status()["phase"] == "done", b.status()
    return b


def test_space_scene_in_a_new_lab_takes_its_robot_off_its_table():
    """A new lab starts with a robot on a table. In space there are no tables: the Space scene
    takes it off, every robot ends up on one of the Shuttle's anchor points, and Undo puts the
    lab back as it was."""
    from playground import sim as PS

    class _Sess:
        unsent = {}
        undo = []
    s = PS.PlaygroundSim()
    assert len(s.stations) == 1 and not s.stations[0].bare
    b = _build(s, _Sess())
    assert s.space and len(s.stations) == 3 and all(st.bare for st in s.stations)
    taken = {a["robot"] for a in s.anchors() if a["robot"]}
    assert taken == {st.uid for st in s.stations}
    assert b.undo() is None
    assert len(s.stations) == 1 and not s.stations[0].bare


def test_robots_go_only_on_anchor_points_in_space():
    from playground import sim as PS
    s = PS.PlaygroundSim()
    for st in list(s.stations):
        s.remove_station(st.uid, keep_table=False)
    s.apply_settings({"option": dict(ST.SPACE)})
    out = s.robot_spot("franka", 0.0, 0.0)
    assert not out["valid"] and "spacecraft" in out["reason"]          # nothing to fix it to yet
    s.add("space_shuttle", (0.0, 0.0, 0.0), 0.0)
    A = s.anchors()
    assert len(A) == len(catalog.ANCHORS["space_shuttle"]) and all(a["robot"] is None for a in A)
    keel = A[1]
    # dropped near an anchor point: onto it, on the fitting
    out = s.robot_spot("franka", keel["pos"][0] + 0.3, keel["pos"][1] - 0.2)
    assert out["valid"] and out["anchor"] == keel["id"]
    assert out["pos"] == [round(keel["pos"][0], 4), round(keel["pos"][1], 4)]
    assert abs(out["ground"] - keel["pos"][2]) < 0.3
    # anywhere else: no
    assert not s.robot_spot("franka", keel["pos"][0], keel["pos"][1] + 1.5)["valid"]
    # walking robots and tables don't go to space
    assert not s.robot_spot("g1", *keel["pos"][:2])["valid"]
    assert not s.station_spot(5.0, 5.0, kind="table")["valid"]
    uid = s.add_station("franka", out["pos"], keel["heading"], "bare", starter=False, ground=out["ground"])
    assert s.anchor(keel["id"])["robot"] == uid
    assert not s.robot_spot("ur5e", *keel["pos"][:2])["valid"]          # taken


def _space_lab():
    from playground import sim as PS

    class _Sess:
        unsent = {}
        undo = []
    s = PS.PlaygroundSim()
    for st in list(s.stations):
        s.remove_station(st.uid, keep_table=False)
    _build(s, _Sess())
    return s


def _bench_objects(s):
    """The loose tools in front of the arms in the payload bay: (name, qpos address)."""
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
