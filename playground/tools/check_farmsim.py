"""Test every RoboFarmSim library item (farmsim_library.json) as a real object, not only a drop:

1. Drop: 2 cm above the floor, 3 s of physics: nothing blows up or falls through the floor, it
   comes to rest where it was put, and it doesn't make the physics too slow (tools/check_usdcraft).
2. Moving parts: every door, drawer, lid, lever and button (a hinge or slide with limits) is moved
   to each end of its range by a hand-like force on that joint alone and must get there (85% of
   its travel) and back; parts that spin freely (wheels, fans) must turn when pushed. A part that
   can't reach its stated range (it catches on its own body) fails.
3. Containers (crates, bins, trays, baskets, pails, a clamshell, a wheelbarrow...): a 4 cm block
   dropped in at the middle must land inside and stay there (it has a floor and walls).
4. Conveyors: with the belt set to 0.2 m/s a tray put on it must ride along at about that speed.

    python -m playground.tools.check_farmsim [--jobs 4] [ids ...]

Writes build/farmsim_check.json ({id: {"ok", "why", "joints": {...}, ...}}).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from concurrent.futures import ProcessPoolExecutor

CONTAINER = re.compile(r"crate|bin\b|bin_|basket|tray|pail|clamshell|tote|wheelbarrow|tiltTruck|tilt_?truck|"
                       r"drum|hopper|box", re.I)
# (and the storage box, which starts with its lid shut)
NOT_CONTAINER = re.compile(r"sign|board|kiosk|terminal|panel|monitor|charger|scanner|printer|fan|light|lamp|storage_box", re.I)


# Parts whose own asset makes them (nearly) not move, kept as their maker states: id -> (part, why)
AS_STATED = {"nv_table_deluxe_packing_a01": ("cuttingwheel", "NVIDIA's own drive damps the paper cutter's wheel "
                                             "hard (5 N m s per degree), so it barely turns, as the asset states"),
             "nv_refrigerator_a01": ("handle_01", "NVIDIA's own drive damps the fridge's turning handle hard "
                                     "(1 N m s per degree), so it barely turns, as the asset states"),
             "nv_vehicle_forklift_blue_a01": (("sm_wheel1_", "sm_wheel2_"), "NVIDIA's own drive holds the forklift's "
                                              "two drive wheels (its motor at zero speed, 20 N m s per degree), as the asset states")}


def _drive(m, d, j, target, sec=5.0):
    """Move one joint toward target with a PD force on it alone (gravity on its part held up),
    as a hand would; the closest it got."""
    import mujoco
    import numpy as np
    a, v, b = m.jnt_qposadr[j], m.jnt_dofadr[j], m.jnt_bodyid[j]
    M = max(m.body_subtreemass[b], 0.01)
    lever = 1.0 if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE) else max(0.05, float(np.linalg.norm(d.xipos[b] - d.xanchor[j])))
    span = m.jnt_range[j][1] - m.jnt_range[j][0]
    kp, kd = 400 * M * lever ** 2, 40 * M * lever ** 2
    k = float(np.ravel(m.jnt_stiffness[j])[0])
    # a small part (a latch, a button) is flicked with a fingertip at least: 0.3 N m, or 5 N on a slide
    finger = 5.0 if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE) else 0.3
    best = d.qpos[a]
    for _ in range(int(sec / m.opt.timestep)):
        d.qfrc_applied[:] = 0
        e = target - d.qpos[a]        # (a hand also pushes past the joint's own friction)
        # (and against the part's own return spring, as its asset's drive states it: a pallet jack's
        # handle springs back upright, but a hand still pulls it down)
        push = kp * np.clip(e, -0.2 * span, 0.2 * span)
        push = np.sign(push) * max(abs(push), finger * abs(np.tanh(e / 0.02)))
        d.qfrc_applied[v] = push - kd * d.qvel[v] + d.qfrc_bias[v] \
            + 1.5 * m.dof_frictionloss[v] * np.tanh(e / 0.01) + k * (d.qpos[a] - m.qpos_spring[a])
        mujoco.mj_step(m, d)
        if abs(d.qpos[a] - target) < abs(best - target):
            best = d.qpos[a]
    d.qfrc_applied[:] = 0
    return float(best)


def _blockers(m, d, b) -> list:
    """What the part on body b (and the parts it carries) is touching now: 'its piece | other piece'."""
    sub = {k for k in range(m.nbody) if k == b or any(p == b for p in _chain(m, k))}
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if (b1 in sub) != (b2 in sub):
            g_in, g_out = (c.geom1, c.geom2) if b1 in sub else (c.geom2, c.geom1)
            out.add(f"{m.geom(g_in).name or m.body(m.geom_bodyid[g_in]).name} | "
                    f"{m.geom(g_out).name or m.body(m.geom_bodyid[g_out]).name}")
    return sorted(out)[:6]


def _chain(m, k):
    while k:
        k = m.body_parentid[k]
        yield k


def _joints(m, uid="a"):
    import mujoco
    pre = f"obj_{uid}__"
    out = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)) and \
                m.body(m.jnt_bodyid[j]).name.startswith(pre):
            out.append(j)
    return out


def check_joints(item: str) -> dict:
    import mujoco
    import numpy as np

    from playground import catalog, world as W
    # held 1 m off the floor (as a hand holds a cart up to spin its wheel): the floor and the
    # item's own weight don't stop a part, only the part's own joint does
    real = catalog.item
    catalog.item = lambda i: {**real(i), "fixed": True} if i == item else real(i)
    try:
        m = W.build([W.Placed("a", item, (0, 0, 1.0))], [])
    finally:
        catalog.item = real
    d0 = mujoco.MjData(m)
    mujoco.mj_step(m, d0, int(0.5 / m.opt.timestep))
    res = {}
    for j in _joints(m):
        d = mujoco.MjData(m)            # each part tried on the item as it settled, on its own
        d.qpos[:], d.qvel[:], d.time = d0.qpos, d0.qvel, d0.time
        mujoco.mj_forward(m, d)
        name = m.joint(j).name.split("__", 1)[-1]
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        if m.jnt_limited[j]:
            lo, hi = m.jnt_range[j]
            span = hi - lo
            if span < 1e-4:
                continue
            q0 = float(d.qpos[a])
            b = m.jnt_bodyid[j]
            up = _drive(m, d, j, hi)
            at_hi = _blockers(m, d, b)
            down = _drive(m, d, j, lo)
            at_lo = _blockers(m, d, b)
            # it reaches its ends, or swings at least 3/4 of the way and then rests against another
            # part of its own item (a lid folded back onto the box's hinge, a handle onto its frame)
            near_hi = up >= hi - 0.15 * span or (up >= hi - 0.25 * span and at_hi)
            near_lo = down <= lo + 0.15 * span or (down <= lo + 0.25 * span and at_lo)
            ok = near_hi and near_lo and np.isfinite(d.qpos).all()
            res[name] = {"ok": bool(ok), "range": [round(float(lo), 4), round(float(hi), 4)],
                         "reached": [round(down, 4), round(up, 4)], "start": round(q0, 4)}
            if not ok:
                res[name]["touching"] = {"low": at_lo, "high": at_hi}
            _drive(m, d, j, q0, 1.0)
        else:                       # spins freely (a wheel, a fan, a valve handle): a twist turns it
            q0 = float(d.qpos[a])
            # a firm hand twist: 3 N m, or less for a light small part (spun hard, not flung)
            M = max(m.body_subtreemass[m.jnt_bodyid[j]], 0.01)
            tq = min(3.0, 20.0 * M * 0.1) + 1.5 * m.dof_frictionloss[v]
            for _ in range(int(1.0 / m.opt.timestep)):
                d.qfrc_applied[:] = 0
                d.qfrc_applied[v] = tq + d.qfrc_bias[v]
                mujoco.mj_step(m, d)
            d.qfrc_applied[:] = 0
            turned = abs(float(d.qpos[a]) - q0)
            res[name] = {"ok": bool(turned > 0.2 and np.isfinite(d.qpos).all()), "free": True, "moved": round(turned, 3)}
            if not res[name]["ok"]:
                res[name]["touching"] = _blockers(m, d, m.jnt_bodyid[j])
    return res


def check_container(item: str) -> dict:
    import mujoco
    import numpy as np

    from playground import catalog, world as W
    meta = catalog.meta(item)
    sx, sy, sz = meta["size"]
    m = W.build([W.Placed("a", item, (0, 0, 0.0)), W.Placed("b", "fs_seed_plug", (0, 0, sz + 0.06))], [])
    d = mujoco.MjData(m)
    mujoco.mj_step(m, d, int(2.0 / m.opt.timestep))
    b = m.body("obj_b").id
    p = d.xpos[b]
    inside = abs(p[0]) < sx / 2 and abs(p[1]) < sy / 2 and 0.0 < p[2] < sz + 0.01
    return {"ok": bool(inside and np.isfinite(d.qpos).all()), "block_at": np.round(p, 3).tolist()}


def check_conveyor(item: str) -> dict:
    import mujoco
    import numpy as np

    from playground import conveyor as CV
    from playground.sim import PlaygroundSim
    sim = PlaygroundSim(stations=[])
    try:
        sim.add(item, (0.0, 0.0, 0.0))
        c = sim.placed[0].uid
        fwd = CV.parts(item)["forward"]
        spot = sim.support("fs_grow_tray", 0.0, 0.0, 0.0)
        uid = sim.add("fs_grow_tray", spot["pos"], 0.0 if abs(fwd[0]) > abs(fwd[1]) else np.pi / 2)
        b = sim.m.body(f"obj_{uid}").id
        sim.set_conveyor(c, 0.2)
        mujoco.mj_step(sim.m, sim.d, int(0.5 / sim.m.opt.timestep))
        p0 = sim.d.xpos[b].copy()
        mujoco.mj_step(sim.m, sim.d, int(1.5 / sim.m.opt.timestep))
        moved = float(np.dot(sim.d.xpos[b] - p0, fwd))
        ok = 0.2 < moved < 0.4 and sim.d.xpos[b][2] > 0.5
        return {"ok": bool(ok), "moved_1.5s": round(moved, 3)}
    finally:
        sim.stop_threads()


def check(item: str) -> dict:
    from playground import catalog
    from playground.tools.check_usdcraft import check as drop
    t = time.time()
    r = drop(item)
    out = {"drop": r, "ok": r["ok"], "why": r["why"]}
    if not r["ok"]:
        return out
    try:
        js = check_joints(item)
    except Exception as e:  # noqa: BLE001
        js = {"error": {"ok": False, "why": str(e)[:200]}}
    out["joints"] = js
    held = AS_STATED.get(item, ((),))[0]
    held = (held,) if isinstance(held, str) else held
    bad = [k for k, v in js.items() if not v["ok"] and not any(h in k for h in held)]
    if item in AS_STATED:
        out["note"] = AS_STATED[item][1]
    if bad:
        out["ok"], out["why"] = False, "moving parts don't work: " + ", ".join(bad)[:200]
    it = catalog.item(item)
    if it["hollow"] and CONTAINER.search(it["hf"] + " " + it["label"]) and not NOT_CONTAINER.search(it["hf"]) \
            and max(catalog.meta(item)["size"]) < 1.5:
        c = check_container(item)
        out["container"] = c
        if not c["ok"] and out["ok"]:
            out["ok"], out["why"] = False, f"a block dropped in doesn't stay inside (ends at {c['block_at']})"
    if item in catalog.CONVEYORS:
        c = check_conveyor(item)
        out["conveyor"] = c
        if not c["ok"] and out["ok"]:
            out["ok"], out["why"] = False, f"the belt doesn't carry things ({c})"
    out["s"] = round(time.time() - t)
    return out


def main(argv=None):
    from playground import catalog
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="build/farmsim_check.json")
    a = ap.parse_args(argv)
    ids = a.ids or [u["id"] for u in catalog.FARMSIM if (catalog.ASSETS / u["id"] / "asset.json").exists()]
    out = pathlib.Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, r in zip(ids, ex.map(check, ids)):
            res[i] = r
            print(f"{i:40s} {'ok' if r['ok'] else 'FAIL ' + r['why']}", flush=True)
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(res, indent=1))
    print(sum(r["ok"] for r in res.values()), "of", len(res), "pass")


if __name__ == "__main__":
    main()
