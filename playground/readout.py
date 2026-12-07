"""Scales that weigh: a balance's pan reads the weight on it, and its screen shows the number.

What it measures: the force that holds the pan up. The pan rides on a slide joint and rests on
the joint's lower stop (as the asset builds it); MuJoCo's "jointlimitfrc" sensor (XML Reference,
sensor/jointlimitfrc) reads the stop's force, which is the pan's own weight plus whatever presses
on it from above. The balance is tared at the pan's own weight, as a real one is at power-on, so
an empty pan reads 0. Like a real load cell it reads only the vertical load: a beaker resting on
it, a robot pressing down, a bump when something lands.

What shows it: seven-segment digits on the asset's own screen, made of thin boxes on the balance's
body, each lit or dark by its colour (MuJoCo's geom_rgba, which the renderer reads every frame).
The robot's cameras see them as they see everything else; the page's 3D view lights the same
digits from the pose stream ("lcd"). Nothing here is told to the AI: it has to look.

The screen shows the reading averaged over each update (UPDATE seconds of simulated time), as a
real balance's display filters its load cell.
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import catalog

UPDATE = 0.1                                   # s of simulated time between screen updates
LIT = [0.78, 0.95, 1.0, 1.0]                   # a lit segment (view3d.js LCD_LIT is the same)
DARK = [0.03, 0.035, 0.04, 1.0]                # an unlit one: faintly there, as on a real screen
SEGMENT_SUFFIX = "_lcd"                        # geom names "obj_<uid>_lcd<k>" (view3d.js finds them)

# Seven segments: a top, b top right, c bottom right, d bottom, e bottom left, f top left, g middle.
GLYPHS = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg",
          "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg", "-": "g", "O": "abcdef",
          "L": "def", " ": ""}


def spec(item: str) -> dict | None:
    return catalog.READOUTS.get(item)


def _screen_frame(meta: dict, sp: dict):
    """The screen's centre, half sizes and axes (right, up, out) in the balance body's frame,
    from the screen part's own mesh."""
    from .world import read_obj
    V, _, _ = read_obj(catalog.ASSETS / sp["item"] / sp["screen"])
    c = V.mean(0)
    _, _, vt = np.linalg.svd(V - c)
    P = (V - c) @ vt.T
    _, short, out = vt
    if out[2] < 0:
        out = -out
    up = short if short[2] >= 0 else -short
    right = np.cross(up, out)
    half = (P.max(0) - P.min(0)) / 2
    top = c + out * (float(((V - c) @ out).max()) + 0.0003)   # just above the screen's face
    return top, half[0], half[1], right, up, out


def _segments(digits: int, decimals: int, width: float, height: float):
    """Every segment's (centre u, centre v, half width, half height) in the screen's plane, in
    order: each digit's a-g, then the decimal point; and the fixed "g" unit after them."""
    H = min(0.62 * 2 * height, 0.9 * 2 * width / (digits * 0.88 + 0.5))   # fits the screen
    W = 0.54 * H
    t = 0.15 * H
    pitch = W + 0.34 * H
    unit_w = 0.6 * W
    total = digits * pitch + unit_w
    u0 = -total / 2 + W / 2
    segs = []
    for k in range(digits):
        u = u0 + k * pitch
        hx, hv = W / 2 - 0.55 * t, H / 4 - 0.55 * t
        segs += [(u, H / 2 - t / 2, hx, t / 2), (u + W / 2 - t / 2, H / 4, t / 2, hv),
                 (u + W / 2 - t / 2, -H / 4, t / 2, hv), (u, -H / 2 + t / 2, hx, t / 2),
                 (u - W / 2 + t / 2, -H / 4, t / 2, hv), (u - W / 2 + t / 2, H / 4, t / 2, hv),
                 (u, 0.0, hx, t / 2)]
    dp = u0 + (digits - decimals - 1) * pitch + W / 2 + (pitch - W) / 2
    segs.append((dp, -H / 2 + t / 2, t / 2, t / 2))
    # The unit, a small "g" (as on a balance's screen): a bowl and a tail below the line.
    gu = u0 + (digits - 1) * pitch + W / 2 + (pitch - W) / 2 + unit_w / 2 + t
    gw, gh, gt = unit_w, 0.5 * H, 0.7 * t
    base = -H / 2 + 0.2 * gh
    unit = [(gu, base + gh - gt / 2, gw / 2, gt / 2), (gu, base + gt / 2, gw / 2, gt / 2),
            (gu - gw / 2 + gt / 2, base + gh / 2, gt / 2, gh / 2), (gu + gw / 2 - gt / 2, base + gh / 2 - 0.2 * gh, gt / 2, 0.7 * gh),
            (gu, base - 0.4 * gh + gt / 2, gw / 2, gt / 2)]
    return segs, unit


def add(world: mujoco.MjSpec, uid: str, item: str, meta: dict):
    """The balance's sensor and screen digits, on a placed balance (world.build)."""
    sp = spec(item)
    bodies = meta["bodies"]
    i = next(k for k, b in enumerate(bodies) if (b.get("joint") or {}).get("name") == sp["joint"])
    world.add_sensor(name=f"obj_{uid}_load", type=mujoco.mjtSensor.mjSENS_JOINTLIMITFRC,
                     objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=f"obj_{uid}__{i}_{sp['joint']}")
    if world.material("lcd_segment") is None:
        world.add_material(name="lcd_segment", emission=1.0, specular=0.0, shininess=0.0)
    top, w, h, right, up, out = _screen_frame(meta, {**sp, "item": item})
    R = np.column_stack([right, up, out])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    body = world.body(f"obj_{uid}")
    segs, unit = _segments(sp["digits"], sp["decimals"], w, h)
    for k, (u, v, hu, hv) in enumerate(segs + unit):
        lit = k >= len(segs)                       # the unit is always lit
        body.add_geom(name=f"obj_{uid}{SEGMENT_SUFFIX}{k}" if not lit else f"obj_{uid}_unit{k - len(segs)}",
                      type=mujoco.mjtGeom.mjGEOM_BOX, size=[hu, hv, 0.0002], pos=list(top + u * right + v * up),
                      quat=list(q), material="lcd_segment", rgba=LIT if lit else DARK,
                      contype=0, conaffinity=0, group=1, mass=0)


def text(grams: float, digits: int, decimals: int, capacity: float) -> str:
    """What the screen shows: the reading right-aligned, "-OL-" past the balance's capacity."""
    if grams > capacity * 1.001 or grams < -capacity:
        return "-OL-".rjust(digits)
    s = f"{grams:.{decimals}f}"
    if s.lstrip("-").strip("0.") == "":
        s = f"{0:.{decimals}f}"              # no "-0.00"
    return s.replace(".", "").rjust(digits)[-digits:]


class Readouts:
    """Every weighing balance in a compiled world, read as physics steps (step) and shown on
    its screen (the model's segment colours, and bits for the page)."""

    def __init__(self, m: mujoco.MjModel, placed):
        self.items = []
        g = abs(float(m.opt.gravity[2])) or 9.81
        for p in placed:
            sp = spec(p.item)
            s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"obj_{p.uid}_load")
            if sp is None or s < 0:
                continue
            j = int(m.sensor_objid[s])
            pan = int(m.jnt_bodyid[j])
            segs = sorted(k for k in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, k) or "")
                          .startswith(f"obj_{p.uid}{SEGMENT_SUFFIX}"))
            self.items.append({"uid": p.uid, "adr": int(m.sensor_adr[s]), "g": g, "sp": sp,
                               "tare": float(m.body_subtreemass[pan]) * g, "segs": segs,
                               "sum": 0.0, "n": 0, "grams": 0.0})
        self.next = 0.0
        self.bits = ""
        if self.items:
            self._show(m)

    def step(self, m: mujoco.MjModel, d: mujoco.MjData):
        for it in self.items:
            it["sum"] += float(d.sensordata[it["adr"]])
            it["n"] += 1
        if d.time >= self.next:
            self.next = d.time + UPDATE
            for it in self.items:
                if it["n"]:
                    it["grams"] = (it["sum"] / it["n"] - it["tare"]) / it["g"] * 1000.0
                it["sum"], it["n"] = 0.0, 0
            self._show(m)

    def _show(self, m: mujoco.MjModel):
        bits = []
        for it in self.items:
            sp = it["sp"]
            shown = text(it["grams"], sp["digits"], sp["decimals"], sp["capacity"])
            on = []
            for ch in shown:
                on += [c in GLYPHS.get(ch, "") for c in "abcdefg"]
            on.append(sp["decimals"] > 0 and shown.strip() != "-OL-")      # the decimal point
            for gid, lit in zip(it["segs"], on):
                m.geom_rgba[gid] = LIT if lit else DARK
            bits.append((it["segs"], on))
        # For the page: one "0"/"1" per segment, in geom order (the order scene3d lists them).
        flat = sorted((gid, lit) for segs, on in bits for gid, lit in zip(segs, on))
        self.bits = "".join("1" if lit else "0" for _, lit in flat)

    def reading(self, uid: str) -> float | None:
        """A balance's last shown reading in grams (for tests; never given to the AI)."""
        return next((it["grams"] for it in self.items if it["uid"] == uid), None)
