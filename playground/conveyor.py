"""Conveyors that run: their belt and rollers carry what lies on them while physics is on.

How (MuJoCo's own feature, XML Reference "geom/surfacevel"): a geom's surface velocity is the
velocity contacts see its surface move at while the geom itself stays put; friction then carries
whatever touches it, as a real belt or powered roller does. MuJoCo's documentation names
conveyor belts as what it is for. So nothing here pushes objects; each conveyor's moving
surfaces are told how fast they move, and MuJoCo's contacts do the rest.

- The belt: the collision shapes the asset's own rubber "belt" material covers
  (tools/convert_simready marks them). Its surface moves at the conveyor's speed along the
  conveyor.
- The rollers: the asset's rollers (its hinged "roller" parts, fixed in place). Each one's
  surface turns about its own axis, so that its top moves at the same speed (angular speed =
  speed / its radius).

The speed is the user's: the object card sets it (sim.PlaygroundSim.set_conveyor). Nothing about
it reaches the robot's AI; it sees the conveyor move on its cameras.
"""
from __future__ import annotations

import re

import mujoco
import numpy as np

from . import catalog

ROLLER = re.compile(r"roller", re.I)


def is_conveyor(item: str) -> bool:
    return item in catalog.CONVEYORS


def default_speed(item: str) -> float:
    return catalog.CONVEYORS.get(item, 0.0)


def _rot(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def _parts(item: str) -> dict:
    """Where a conveyor's belt and rollers are, from its asset (catalog.meta): the belt's
    collision shapes [(body index, shape index)], the rollers' [(body index, its axis in the
    asset's frame)], and the direction it carries things ("forward", in the asset's frame:
    across the rollers, along its longer side)."""
    meta = catalog.meta(item)
    bodies = meta.get("bodies") or []
    belt = [(i, k) for i, b in enumerate(bodies) for k, c in enumerate(b["collision_parts"]) if c.get("belt")]
    rollers = []
    for i, b in enumerate(bodies):
        j = b.get("joint")
        if j and j.get("type") == "hinge" and ROLLER.search(b["name"]):
            axis = _rot(b["frame"][3:]) @ np.array(j["axis"], float)
            rollers.append((i, axis / (np.linalg.norm(axis) or 1.0)))
    size = np.array(meta["size"], float)
    if rollers:            # across the rollers, horizontal
        a = rollers[0][1]
        fwd = np.cross([0.0, 0.0, 1.0], a)
    else:                  # along the longer side
        fwd = np.array([1.0, 0.0, 0.0]) if size[0] >= size[1] else np.array([0.0, 1.0, 0.0])
    fwd = fwd / (np.linalg.norm(fwd) or 1.0)
    # forward is towards +x or +y of the asset, whichever it runs along
    if fwd[int(np.argmax(np.abs(fwd[:2])))] < 0:
        fwd = -fwd
    return {"belt": belt, "rollers": rollers, "forward": fwd}


_CACHE: dict = {}


def parts(item: str) -> dict:
    if item not in _CACHE:
        _CACHE[item] = _parts(item)
    return _CACHE[item]


def _geoms(m: mujoco.MjModel, name: str) -> list[int]:
    """The collision geoms named <name>_col<k> (world._part_geoms)."""
    out, k = [], 0
    while True:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_col{k}")
        if g < 0:
            return out
        out.append(g)
        k += 1


def _geom_world_rot(m: mujoco.MjModel, g: int) -> np.ndarray:
    """A geom's orientation in the world, from the model alone: a conveyor is fixed (no joint),
    its bodies hang straight off the world."""
    R = _rot(m.geom_quat[g])
    b = int(m.geom_bodyid[g])
    while b > 0:
        R = _rot(m.body_quat[b]) @ R
        b = int(m.body_parentid[b])
    return R


def apply(m: mujoco.MjModel, uid: str, item: str, speed: float):
    """Set a placed conveyor's belt and rollers moving at speed (m/s; negative runs it backwards)."""
    meta = catalog.meta(item)
    bodies = meta.get("bodies") or []
    if not bodies:
        return
    pt = parts(item)
    root = next(i for i, b in enumerate(bodies) if b.get("root"))
    names = [f"obj_{uid}" if b.get("root") else f"obj_{uid}__{i}" for i, b in enumerate(bodies)]
    rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, names[root])
    if rb < 0:
        return
    # the asset's frame in the world: the main body's, less the main part's own pose in the asset
    R_body = np.eye(3)
    b = rb
    while b > 0:
        R_body = _rot(m.body_quat[b]) @ R_body
        b = int(m.body_parentid[b])
    R_asset = R_body @ _rot(bodies[root]["frame"][3:]).T
    fwd = R_asset @ pt["forward"]
    for i, k in pt["belt"]:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{names[i]}_col{k}")
        if g >= 0:
            m.geom_surfacevel[g, :3] = _geom_world_rot(m, g).T @ (speed * fwd)
            m.geom_surfacevel[g, 3:] = 0.0
    for i, axis in pt["rollers"]:
        a = R_asset @ axis
        s = 1.0 if np.dot(np.cross(a, [0.0, 0.0, 1.0]), fwd) > 0 else -1.0
        for g in _geoms(m, names[i]):
            Rg = _geom_world_rot(m, g)
            a_g = Rg.T @ a
            # the roller's radius: its shape's half-size across its own axis (geom_aabb, the
            # shape's box in its own frame, centred on the roller's axis)
            half = np.array(m.geom_aabb[g, 3:])
            perp = [h for h, c in zip(half, np.abs(a_g)) if c < 0.5]
            r = max(perp) if perp else float(np.max(half))
            m.geom_surfacevel[g, :3] = 0.0
            m.geom_surfacevel[g, 3:] = (s * speed / max(r, 1e-3)) * a_g
    m.flg_surfacevel = 1


def wake(m: mujoco.MjModel, d: mujoco.MjData):
    """Wake whatever MuJoCo has put to sleep (scenes with its sleep flag on, the Factory), so a
    box resting on a conveyor that was stopped rides off when it starts. MuJoCo's way to wake a
    sleeping tree by hand ("Sleeping", Simulation chapter): write -0.0 to its velocity, which
    wakes it with no other effect. Trees that are awake are left alone."""
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(m.jnt_dofadr[j])
            if d.qvel[a] == 0.0:
                d.qvel[a] = -0.0


def apply_all(m: mujoco.MjModel, placed: list):
    for p in placed:
        if is_conveyor(p.item):
            apply(m, p.uid, p.item, speed_of(p))


def clamp(speed: float) -> float:
    """A speed the user may set: up to catalog.CONVEYOR_MAX_SPEED either way, to the mm/s."""
    v = float(speed)
    if not np.isfinite(v):
        return 0.0
    return round(max(-catalog.CONVEYOR_MAX_SPEED, min(catalog.CONVEYOR_MAX_SPEED, v)), 3)


def speed_of(p) -> float:
    s = getattr(p, "speed", None)
    return default_speed(p.item) if s is None else float(s)
