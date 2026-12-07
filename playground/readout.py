"""Scales that weigh: each scale reads the weight on it, and its own screen shows the number.

What it measures (two official MuJoCo sensors, XML Reference "sensor"):
- "limit": a pan on a slide joint resting on the joint's lower stop (the analytical balance).
  The "jointlimitfrc" sensor reads the stop's force: the pan's own weight plus whatever presses
  on it from above, tared at the pan's weight as a real balance is at power-on. It reads the
  vertical load only, like a load cell.
- "touch": every other scale. A "touch" sensor's site covers the scale's weighing surface (its
  pan, platform or lid, found from its collision shapes; for a luggage scale, its hook) and reads
  the normal force of everything resting on it.
Both read what a real scale would: a beaker resting on it, a robot pressing down, a bump.

What shows it: seven-segment digits on the scale's own screen, made of thin boxes on the scale's
body, lit or dark by their colour (MuJoCo's geom_rgba, which the renderer reads every frame),
over a plate in the screen's own colour that covers the picture of a reading the asset came with.
The robot's cameras see them as they see everything else; the page's 3D view lights the same
digits from the pose stream ("lcd" bits; their colours come with the scene, "lcd").
Nothing here is told to the AI: it has to look.

Where each scale's screen and weighing surface are, and what it shows (digits, decimals,
capacity, unit, screen style), is in scales.json (tools/calibrate_scales.py). The screen shows
the reading averaged over each update (UPDATE seconds of simulated time), as a real one filters
its load cell.
"""
from __future__ import annotations

import mujoco
import numpy as np

from . import catalog

UPDATE = 0.1                                   # s of simulated time between screen updates
SEGMENT_SUFFIX = "_lcd"                        # geom names "obj_<uid>_lcd<k>" (view3d.js finds them)

# Screen styles: the screen's plate, a lit segment, an unlit one (faintly there, as on a real
# screen). None: no plate (the asset's own screen is already blank).
STYLES = {
    "vfd": {"back": None, "on": [0.78, 0.95, 1.0, 1.0], "off": [0.03, 0.035, 0.04, 1.0]},
    "oled": {"back": [0.01, 0.01, 0.012, 1.0], "on": [0.92, 0.95, 0.95, 1.0], "off": [0.03, 0.03, 0.035, 1.0]},
    "oled_green": {"back": [0.01, 0.02, 0.015, 1.0], "on": [0.35, 1.0, 0.45, 1.0], "off": [0.03, 0.05, 0.035, 1.0]},
    "blue": {"back": [0.15, 0.5, 1.0, 1.0], "on": [0.01, 0.03, 0.12, 1.0], "off": [0.13, 0.45, 0.92, 1.0]},
    "lightblue": {"back": [0.65, 0.85, 1.0, 1.0], "on": [0.02, 0.03, 0.08, 1.0], "off": [0.6, 0.79, 0.93, 1.0]},
    "cyan": {"back": [0.55, 1.0, 1.0, 1.0], "on": [0.02, 0.04, 0.05, 1.0], "off": [0.5, 0.92, 0.92, 1.0]},
    "gray": {"back": [0.70, 0.74, 0.70, 1.0], "on": [0.04, 0.05, 0.04, 1.0], "off": [0.66, 0.70, 0.66, 1.0]},
    "olive": {"back": [0.62, 0.64, 0.45, 1.0], "on": [0.04, 0.05, 0.03, 1.0], "off": [0.58, 0.60, 0.42, 1.0]},
    "white": {"back": [0.97, 0.97, 0.97, 1.0], "on": [0.05, 0.1, 0.25, 1.0], "off": [0.94, 0.94, 0.94, 1.0]},
}
LIT, DARK = STYLES["vfd"]["on"], STYLES["vfd"]["off"]
LAYER = 0.0003            # how far the plate stands off the screen, and the digits off the plate (m)

# Seven segments: a top, b top right, c bottom right, d bottom, e bottom left, f top left, g middle.
GLYPHS = {"0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg", "5": "acdfg",
          "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg", "-": "g", "O": "abcdef",
          "L": "def", " ": ""}


def spec(item: str) -> dict | None:
    return catalog.READOUTS.get(item)


def _layout(sp: dict):
    """Every segment's (u, v, half width, half height, turn) on the screen (u right, v up, metres
    from its centre), in order: each digit's a-g, then the decimal point; and the unit after."""
    w, h = sp["screen"]["half"]
    digits, decimals = sp["digits"], sp["decimals"]
    unit_cells = 1.3 if sp["unit"] == "kg" else 0.75
    H = min(0.62 * 2 * h, 0.9 * 2 * w / (digits * 0.88 + unit_cells * 0.54 + 0.2))
    W_ = 0.54 * H
    t = 0.15 * H
    pitch = W_ + 0.34 * H
    unit_w = unit_cells * W_
    total = digits * pitch + unit_w
    u0 = -total / 2 + W_ / 2
    segs = []
    for k in range(digits):
        u = u0 + k * pitch
        hx, hv = W_ / 2 - 0.55 * t, H / 4 - 0.55 * t
        segs += [(u, H / 2 - t / 2, hx, t / 2, 0), (u + W_ / 2 - t / 2, H / 4, t / 2, hv, 0),
                 (u + W_ / 2 - t / 2, -H / 4, t / 2, hv, 0), (u, -H / 2 + t / 2, hx, t / 2, 0),
                 (u - W_ / 2 + t / 2, -H / 4, t / 2, hv, 0), (u - W_ / 2 + t / 2, H / 4, t / 2, hv, 0),
                 (u, 0.0, hx, t / 2, 0)]
    segs.append((u0 + (digits - decimals - 1) * pitch + pitch / 2, -H / 2 + t / 2, t / 2, t / 2, 0))
    # The unit, small letters: "g" (a bowl and a tail below the line), "kg" (a k before it).
    x = u0 + (digits - 1) * pitch + W_ / 2 + (pitch - W_) / 2 + t
    gw, gh, gt = 0.6 * W_, 0.5 * H, 0.7 * t
    base = -H / 2 + 0.2 * gh
    unit = []
    if sp["unit"] == "kg":
        kx = x + gw * 0.2
        unit += [(kx, base + 0.75 * gh, gt / 2, 0.75 * gh, 0),
                 (kx + gw * 0.3, base + 0.5 * gh, gt / 2, 0.36 * gh, -0.8),
                 (kx + gw * 0.3, base + 0.15 * gh, gt / 2, 0.3 * gh, 0.8)]
        x = kx + gw * 0.55
    gu = x + gw / 2
    unit += [(gu, base + gh - gt / 2, gw / 2, gt / 2, 0), (gu, base + gt / 2, gw / 2, gt / 2, 0),
             (gu - gw / 2 + gt / 2, base + gh / 2, gt / 2, gh / 2, 0),
             (gu + gw / 2 - gt / 2, base + 0.3 * gh, gt / 2, 0.7 * gh, 0),
             (gu, base - 0.4 * gh + gt / 2, gw / 2, gt / 2, 0)]
    return segs, unit


def add(world: mujoco.MjSpec, uid: str, item: str, meta: dict):
    """A scale's sensor, and its screen's plate and digits, on a placed scale (world.build)."""
    sp = spec(item)
    if sp["sensor"] == "limit":
        bodies = meta["bodies"]
        i = next(k for k, b in enumerate(bodies) if (b.get("joint") or {}).get("name") == sp["joint"])
        world.add_sensor(name=f"obj_{uid}_load", type=mujoco.mjtSensor.mjSENS_JOINTLIMITFRC,
                         objtype=mujoco.mjtObj.mjOBJ_JOINT, objname=f"obj_{uid}__{i}_{sp['joint']}")
    else:
        tc = sp["touch"]
        world.body(f"obj_{uid}{tc['body']}").add_site(
            name=f"obj_{uid}_pan", type=mujoco.mjtGeom.mjGEOM_BOX, pos=tc["pos"], quat=tc["quat"],
            size=tc["size"], group=5, rgba=[0, 0, 0, 0])
        world.add_sensor(name=f"obj_{uid}_load", type=mujoco.mjtSensor.mjSENS_TOUCH,
                         objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"obj_{uid}_pan")
    if world.material("lcd_glow") is None:
        world.add_material(name="lcd_glow", emission=1.0, specular=0.0, shininess=0.0)
        world.add_material(name="lcd_plate", emission=0.3, specular=0.1, shininess=0.2)
    sc = sp["screen"]
    style = STYLES[sp["style"]]
    right, up, out = (np.asarray(a) for a in sc["axes"])
    c = np.asarray(sc["pos"])
    body = world.body(f"obj_{uid}")
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([right, up, out]).flatten())

    def box(name, u, v, hu, hv, turn, lift, rgba, material):
        qq = np.zeros(4)
        mujoco.mju_mulQuat(qq, q, np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)]))
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hu, hv, LAYER / 3],
                      pos=list(c + u * right + v * up + lift * out), quat=list(qq), material=material,
                      rgba=rgba, contype=0, conaffinity=0, group=1, mass=0)
    lift = LAYER
    if style["back"] is not None and sc.get("backing", True):
        box(f"obj_{uid}_screenplate", 0, 0, sc["half"][0], sc["half"][1], 0, LAYER, style["back"], "lcd_plate")
        lift = 2 * LAYER
    segs, unit = _layout(sp)
    for k, (u, v, hu, hv, turn) in enumerate(segs):
        box(f"obj_{uid}{SEGMENT_SUFFIX}{k}", u, v, hu, hv, turn, lift, style["off"], "lcd_glow")
    for k, (u, v, hu, hv, turn) in enumerate(unit):       # the unit is always lit
        box(f"obj_{uid}_unit{k}", u, v, hu, hv, turn, lift, style["on"], "lcd_glow")


def text(value: float, digits: int, decimals: int, capacity: float) -> str:
    """What the screen shows: the reading right-aligned, "-OL-" past the scale's capacity."""
    if value > capacity * 1.001 or value < -capacity:
        return "-OL-".rjust(digits)
    s = f"{value:.{decimals}f}"
    if s.lstrip("-").strip("0.") == "":
        s = f"{0:.{decimals}f}"              # no "-0.00"
    s = s.replace(".", "")
    return s.rjust(digits) if len(s) <= digits else "-OL-".rjust(digits)


class Readouts:
    """Every weighing scale in a compiled world, read as physics steps (step) and shown on its
    screen (the model's segment colours, and bits for the page)."""

    def __init__(self, m: mujoco.MjModel, placed):
        self.items = []
        g = abs(float(m.opt.gravity[2])) or 9.81
        for p in placed:
            sp = spec(p.item)
            s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, f"obj_{p.uid}_load")
            if sp is None or s < 0:
                continue
            tare = 0.0
            if sp["sensor"] == "limit":
                tare = float(m.body_subtreemass[m.jnt_bodyid[m.sensor_objid[s]]]) * g
            segs = sorted(k for k in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, k) or "")
                          .startswith(f"obj_{p.uid}{SEGMENT_SUFFIX}"))
            self.items.append({"uid": p.uid, "adr": int(m.sensor_adr[s]), "g": g, "sp": sp,
                               "style": STYLES[sp["style"]], "tare": tare, "segs": segs,
                               "scale": 1000.0 if sp["unit"] == "g" else 1.0,
                               "sum": 0.0, "n": 0, "value": 0.0})
        self.next = 0.0
        self.bits = ""
        # For the page: each segment's lit and unlit colour, in geom order (as scene3d lists them).
        self.colors = [c for _, c in sorted((gid, [it["style"]["on"], it["style"]["off"]])
                                            for it in self.items for gid in it["segs"])]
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
                    it["value"] = (it["sum"] / it["n"] - it["tare"]) / it["g"] * it["scale"]
                it["sum"], it["n"] = 0.0, 0
            self._show(m)

    def _show(self, m: mujoco.MjModel):
        lit = []
        for it in self.items:
            sp, st = it["sp"], it["style"]
            shown = text(it["value"], sp["digits"], sp["decimals"], sp["capacity"])
            on = []
            for ch in shown:
                on += [c in GLYPHS.get(ch, "") for c in "abcdefg"]
            on.append(sp["decimals"] > 0 and shown.strip() != "-OL-")      # the decimal point
            for gid, o in zip(it["segs"], on):
                m.geom_rgba[gid] = st["on"] if o else st["off"]
            lit += zip(it["segs"], on)
        self.bits = "".join("1" if o else "0" for _, o in sorted(lit))

    def reading(self, uid: str) -> float | None:
        """A scale's last shown reading, in its unit (for tests; never given to the AI)."""
        return next((it["value"] for it in self.items if it["uid"] == uid), None)
