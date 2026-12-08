"""AI-made objects: things a language model built from simple shapes (a scene made from a photo,
playground/photoscene.py), as small MuJoCo models of their own.

Each one is checked before it goes into a scene:
  clean(xml)     only plain MuJoCo shapes, bodies, hinge and slide joints, masses and colours
                 are kept (no files, meshes, plugins, lights, cameras or actuators), with limits
                 on how many parts it has and how big it is;
  measure(xml)   compiled on its own: its size, its bottom centre (the item's place, as for
                 library items) and its mass;
  shake(...)     a short physics test on a floor: nothing blows up, a loose thing comes to rest
                 where it was put down and doesn't sink.

An object that passes is registered under an id "ai_<hex>" and then works like a library item
(catalog.item / catalog.meta look here first), drawn by the browser from its shapes. Its
definition is saved with the session (Session.layout()["ai_items"]), so a saved or copied
session brings its AI-made objects with it.
"""
from __future__ import annotations

import math
import os
import re
import threading
import warnings
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

PREFIX = "ai_"
TAB = "AI-made"
MAX_BODIES = 40
MAX_GEOMS = 160
MAX_JOINTS = 24
MAX_SIZE = 20.0         # m, along any side (a whole wall of a large room)
MAX_XML = 60_000        # characters
MIN_HALF = 0.0015        # m: every shape at least 3 mm thick, so a thin fork or plate can't slip through a tabletop

# The picture an AI-made object shows where library objects show their thumbnail.
THUMB_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 256 256">'
             '<rect width="256" height="256" rx="28" fill="#EFF4FF"/><g fill="none" stroke="#2563EB" stroke-width="9" '
             'stroke-linejoin="round"><path d="M128 52l66 36v80l-66 36-66-36V88z"/><path d="M62 88l66 36 66-36M128 124v80"/></g>'
             '<path d="M196 40l5 13 13 5-13 5-5 13-5-13-13-5 13-5z" fill="#2563EB"/></svg>')

_REG: dict[str, dict] = {}
_LOCK = threading.Lock()


class Bad(ValueError):
    """Why an AI-made object can't be used (sent back to the model to fix)."""


# ------------------------------------------------------------------ the registry
def is_ai(id_: str) -> bool:
    return str(id_).startswith(PREFIX)


def get(id_: str) -> dict | None:
    return _REG.get(id_)


def item(id_: str) -> dict:
    d = _REG[id_]
    return {"id": id_, "tab": TAB, "label": d["label"], "hf": "", "hollow": False, "fixed": bool(d["fixed"]),
            "soft": None, "ai": True}


def meta(id_: str) -> dict:
    d = _REG[id_]
    parts, friction = describe(d["xml"])
    return {"mjcf_xml": d["xml"], "size": list(d["size"]), "frame": {"pos": list(d["frame"])},
            "mass": d["mass"], "label": d["label"], "parts": parts, "friction": friction}


# Words for moving parts, found in the names the model gives them ("cab_door_l" -> door);
# a part with no such word is a "hinged part" or "sliding part".
_PART_WORDS = {w: w for w in ("door", "drawer", "lid", "flap", "hatch", "window", "sash", "blind", "shutter",
                              "shelf", "tray", "wheel", "caster", "seat", "screen", "knob", "dial", "handle",
                              "lever", "cap", "valve", "tap", "faucet", "arm", "hood", "cover", "panel", "button",
                              "switch", "chair", "stool", "leg", "rack", "basket", "sliding", "slider")}
_PART_WORDS.update({"castor": "caster", "sliding": "sliding part", "slider": "sliding part"})


def describe(xml: str) -> tuple[str, float | None]:
    """("2 doors and 1 drawer", 0.6): the object's moving parts in words, and its usual friction."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return "", None
    names: list[str] = []
    for body in root.iter("body"):
        js = [j for j in body.findall("joint") if j.get("type", "hinge") in ("hinge", "slide")]
        if not js:
            continue
        raw = re.sub(r"[_\-]+", " ", body.get("name") or "").lower()
        word = next((w for w in _PART_WORDS if re.search(rf"\b{w}", raw)), None)
        nm = _PART_WORDS.get(word) if word else ("sliding part" if js[0].get("type") == "slide" else "hinged part")
        names.append(nm)
    counts: dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    words = [f"{k} {n}{'' if k == 1 or n.endswith('s') else 's'}" if k > 1 else f"1 {n}" for n, k in counts.items()]
    parts = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1] if words else ""
    fr = [float(g.get("friction").split()[0]) for g in root.iter("geom")
          if g.get("friction") and g.get("friction").split()[0].replace(".", "", 1).isdigit()]
    friction = round(max(set(fr), key=fr.count), 2) if fr else 1.0      # MuJoCo's default is 1
    return parts, friction


def register(label: str, xml: str, fixed: bool, size, frame, mass: float, id_: str | None = None) -> str:
    id_ = id_ or PREFIX + os.urandom(5).hex()
    with _LOCK:
        _REG[id_] = {"label": str(label)[:60] or "AI-made object", "xml": xml, "fixed": bool(fixed),
                     "size": [float(v) for v in size], "frame": [float(v) for v in frame], "mass": float(mass)}
    return id_


def export(ids) -> dict:
    """The definitions of these AI-made objects, for saving with a session."""
    return {i: dict(_REG[i]) for i in ids if i in _REG}


def load(defs) -> list[str]:
    """AI-made objects saved with a session, registered again (each checked as when it was made)."""
    out = []
    if not isinstance(defs, dict):
        return out
    for id_, d in list(defs.items())[:200]:
        if not (isinstance(d, dict) and re.match(r"^ai_[0-9a-f]{6,20}$", str(id_))):
            continue
        if id_ in _REG:
            out.append(id_)
            continue
        try:
            xml = clean(str(d.get("xml", "")))
            size, frame, mass = measure(xml)
        except Exception as e:  # noqa: BLE001
            print(f"ignoring a saved AI-made object {id_}: {e}")
            continue
        register(str(d.get("label") or ""), xml, bool(d.get("fixed")), size, frame, mass, id_=id_)
        out.append(id_)
    return out


# ------------------------------------------------------------------ cleaning the model's XML
SHAPES = {"box", "sphere", "capsule", "cylinder", "ellipsoid"}
_POSE = {"pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"}
_ALLOWED = {
    "geom": _POSE | {"name", "type", "size", "fromto", "rgba", "material", "mass", "density", "friction",
                     "condim", "solref", "solimp", "margin", "gap", "priority", "contype", "conaffinity"},
    "body": _POSE | {"name", "gravcomp"},     # gravcomp: a counterweighted sash, a blind's cord lock
    "joint": {"name", "type", "axis", "pos", "range", "limited", "damping", "armature", "stiffness",
              "frictionloss", "springref", "ref"},
    "inertial": {"pos", "quat", "euler", "axisangle", "mass", "diaginertia", "fullinertia"},
    "material": {"name", "rgba", "specular", "shininess", "reflectance", "emission", "texture", "texrepeat",
                 "texuniform"},
    "site": _POSE | {"name", "type", "size", "rgba", "fromto"},
}
_NAME = re.compile(r"[^\w.-]")


def _num_list(v: str, n_min: int = 1, n_max: int = 12):
    try:
        xs = [float(x) for x in v.split()]
    except ValueError:
        raise Bad(f"'{v[:40]}' isn't a list of numbers") from None
    if not n_min <= len(xs) <= n_max or not all(math.isfinite(x) for x in xs):
        raise Bad(f"'{v[:40]}' isn't a list of numbers")
    return xs


def clean(xml: str) -> str:
    """The model's MJCF for one object, kept to plain shapes, bodies and joints. Raises Bad."""
    xml = (xml or "").strip()
    if not xml:
        raise Bad("the object has no MuJoCo model")
    if len(xml) > MAX_XML:
        raise Bad("the object's model is too long: use fewer, simpler shapes")
    if re.search(r"<!DOCTYPE|<!ENTITY|<\?xml-stylesheet", xml, re.I):
        raise Bad("the model may not use DOCTYPE or ENTITY")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as e:
        raise Bad(f"the object's XML isn't valid ({e})") from None
    if root.tag != "mujoco":
        raise Bad("the object's model must be one <mujoco> element")
    out = ET.Element("mujoco", {"model": "ai_object"})
    comp = root.find("compiler")
    angle = (comp.get("angle") if comp is not None else None) or "degree"
    if angle not in ("degree", "radian"):
        raise Bad("compiler angle must be degree or radian")
    ET.SubElement(out, "compiler", {"angle": angle, "autolimits": "true"})
    mats = set()
    asset = root.find("asset")
    if asset is not None:
        a_out = ET.SubElement(out, "asset")
        texs = set()
        for t in asset.findall("texture"):     # MuJoCo's built-in patterns only: no files
            attrs = _texture(t)
            if attrs and len(texs) < MAX_TEXTURES:
                texs.add(attrs["name"])
                ET.SubElement(a_out, "texture", attrs)
        for m in asset:
            if m.tag != "material":
                continue        # meshes would read files
            attrs = _attrs(m, "material")
            if "name" not in attrs:
                continue
            if attrs.get("texture") not in texs:
                for k in ("texture", "texrepeat", "texuniform"):
                    attrs.pop(k, None)
            mats.add(attrs["name"])
            ET.SubElement(a_out, "material", attrs)
    wb = root.find("worldbody")
    if wb is None:
        raise Bad("the object's model has no <worldbody>")
    count = {"body": 0, "geom": 0, "joint": 0}
    w_out = ET.SubElement(out, "worldbody")
    _copy_children(wb, w_out, mats, count, top=True)
    if count["geom"] == 0:
        raise Bad("the object has no shapes (geoms)")
    return ET.tostring(out, encoding="unicode")


def _attrs(el, tag: str) -> dict:
    keep = {}
    for k, v in el.attrib.items():
        if k not in _ALLOWED[tag]:
            continue
        v = str(v).strip()
        if k in ("name", "material", "texture"):
            v = _NAME.sub("_", v)[:60]
            if not v:
                continue
        elif k == "type":
            pass
        elif k in ("limited", "texuniform"):
            if v not in ("true", "false", "auto"):
                continue
        else:
            _num_list(v)
        keep[k] = v
    return keep


MAX_TEXTURES = 6
TEX_PX = 512


def _texture(t) -> dict | None:
    """A <texture> kept only as one of MuJoCo's built-in 2D patterns (checker, flat, gradient, with
    its marks and random dots): wood boards, tiles, a woven rug, made at compile time, never read
    from a file. None if it isn't one."""
    a = t.attrib
    name = _NAME.sub("_", str(a.get("name", "")))[:60]
    if not name or a.get("type", "2d") != "2d" or a.get("builtin") not in ("checker", "flat", "gradient") \
            or any(k in a for k in ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback",
                                    "content")):
        return None
    out = {"name": name, "type": "2d", "builtin": a["builtin"]}
    try:
        for k in ("rgb1", "rgb2", "markrgb"):
            if k in a:
                v = _num_list(a[k], 3, 3)
                out[k] = " ".join(f"{min(1.0, max(0.0, x)):g}" for x in v)
        if a.get("mark") in ("none", "edge", "cross", "random"):
            out["mark"] = a["mark"]
        if "random" in a:
            out["random"] = f"{min(1.0, max(0.0, _num_list(a['random'], 1, 1)[0])):g}"
        for k in ("width", "height"):
            out[k] = str(int(min(TEX_PX, max(8, _num_list(a.get(k, "256"), 1, 1)[0]))))
    except Bad:
        return None
    return out


def _copy_children(src, dst, mats, count, top=False):
    for el in src:
        tag = el.tag
        if tag in ("freejoint",) or (tag == "joint" and el.get("type") == "free"):
            continue                       # the playground adds its own (loose things)
        if tag not in ("body", "geom", "joint", "inertial", "site"):
            continue                       # lights, cameras, actuators, frames, includes: dropped
        if top and tag in ("joint", "inertial"):
            continue                       # nothing joins the object itself to the world
        attrs = _attrs(el, tag)
        if tag == "geom":
            t = attrs.get("type", "sphere")
            if t not in SHAPES:
                raise Bad(f"geom type '{t}' isn't allowed: use box, cylinder, capsule, sphere or ellipsoid")
            if "size" not in attrs and "fromto" not in attrs:
                raise Bad(f"a {t} geom has no size")
            sizes = _num_list(attrs.get("size", "0.01"))
            for v in sizes:
                if v < 0 or v > MAX_SIZE:
                    raise Bad(f"a geom size of {v} m is out of range")
            if "size" in attrs and min(sizes) < MIN_HALF:     # nothing thinner than 3 mm
                attrs["size"] = " ".join(f"{max(v, MIN_HALF):g}" for v in sizes)
            if attrs.get("material") and attrs["material"] not in mats:
                attrs.pop("material")
            for k in ("mass", "density"):
                if k in attrs and float(attrs[k].split()[0]) < 0:
                    raise Bad("a geom's mass or density is negative")
            count["geom"] += 1
        elif tag == "joint":
            t = attrs.get("type", "hinge")
            if t not in ("hinge", "slide"):
                raise Bad(f"joint type '{t}' isn't allowed: use hinge or slide")
            attrs["type"] = t
            count["joint"] += 1
        elif tag == "body":
            if "gravcomp" in attrs and not 0 <= float(attrs["gravcomp"].split()[0]) <= 1:
                attrs.pop("gravcomp")
            count["body"] += 1
        if count["geom"] > MAX_GEOMS or count["body"] > MAX_BODIES or count["joint"] > MAX_JOINTS:
            raise Bad(f"the object is too detailed (at most {MAX_BODIES} bodies, {MAX_GEOMS} geoms, "
                      f"{MAX_JOINTS} joints)")
        new = ET.SubElement(dst, tag, attrs)
        if tag == "body":
            _copy_children(el, new, mats, count)
    # unique names (the playground keeps joint positions by name)
    if top:
        _name_all(dst)


def _name_all(root):
    used: set = set()
    for tag, pre in (("body", "b"), ("joint", "j"), ("geom", "g"), ("site", "s")):
        k = 0
        for el in root.iter(tag):
            n = el.get("name")
            if not n or n in used:
                while f"{pre}{k}" in used:
                    k += 1
                n = f"{pre}{k}"
                el.set("name", n)
            used.add(n)


def freeze(xml: str, joint: str) -> str:
    """The object with one moving part held in place (its joint taken out: the part is then fixed
    to the body it hangs on), for a part that still jams after every fix."""
    root = ET.fromstring(xml)
    for body in root.iter("body"):
        for j in body.findall("joint"):
            if j.get("name") == joint:
                body.remove(j)
                return ET.tostring(root, encoding="unicode")
    raise Bad(f"no moving part named '{joint}'")


def failing_joint(err: str) -> str | None:
    """The moving part an inspect() failure names, if it names one."""
    m = re.match(r"its moving part '([^']+)' ", err or "")
    return m.group(1) if m else None


# ------------------------------------------------------------------ measuring and testing
def _compile(xml: str) -> mujoco.MjModel:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return mujoco.MjSpec.from_string(xml).compile()
    except Exception as e:  # noqa: BLE001
        raise Bad(f"MuJoCo couldn't load the object: {str(e).splitlines()[0][:300]}") from None


def _bounds(m: mujoco.MjModel, d: mujoco.MjData, bodies=None):
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(m.ngeom):
        if bodies is not None and int(m.geom_bodyid[g]) not in bodies:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = d.geom_xmat[g].reshape(3, 3)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
        w = corners @ R.T + d.geom_xpos[g]
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    return lo, hi


def measure(xml: str):
    """(size [x, y, z], frame [where the model's origin sits from the item's bottom centre], mass)."""
    m = _compile(xml)
    if m.ngeom == 0:
        raise Bad("the object has no shapes")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lo, hi = _bounds(m, d)
    size = hi - lo
    if not np.all(np.isfinite(size)) or size.max() > MAX_SIZE:
        raise Bad(f"the object is {size.max():.1f} m across: too big (at most {MAX_SIZE:.0f} m)")
    if size.min() < 0.002:
        size = np.maximum(size, 0.002)
    mass = float(m.body_mass[1:].sum())
    if not math.isfinite(mass) or mass <= 0:
        raise Bad("the object has no mass")
    if mass > 20000:
        raise Bad(f"the object weighs {mass:.0f} kg: check the masses and densities")
    centre = (lo + hi) / 2
    frame = [-float(centre[0]), -float(centre[1]), -float(lo[2])]
    return [round(float(v), 5) for v in size], [round(v, 5) for v in frame], round(mass, 4)


SHAKE_S = 1.5


def shake(id_: str) -> None:
    """The object alone on a floor for a moment of physics, put together as the playground puts
    it into a scene (world._add_mjcf). Raises Bad with what went wrong."""
    from . import settings as ST
    from . import world as W
    d0 = _REG[id_]
    fixed = bool(d0["fixed"])
    spec = mujoco.MjSpec.from_string(
        '<mujoco><compiler angle="radian" autolimits="true"/>'
        f'<option {W._xml_attrs(ST.option_attrs(W.OPTION, {}))}/>'
        '<worldbody><geom name="floor" type="plane" size="5 5 0.1"/></worldbody></mujoco>')
    p = W.Placed("t", id_, (0.0, 0.0, 0.001), 0.0)
    W._add_mjcf(spec, p, meta(id_), fixed)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = spec.compile()
    except Exception as e:  # noqa: BLE001
        raise Bad(f"MuJoCo couldn't load the object: {str(e).splitlines()[0][:300]}") from None
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    root = m.body("obj_t").id
    start = d.xpos[root].copy()
    n = int(SHAKE_S / m.opt.timestep)
    for _ in range(n):
        mujoco.mj_step(m, d)
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            raise Bad("the physics blew up (numbers went to infinity): check masses, joint limits and "
                      "parts that start inside each other")
    if d.warning[int(mujoco.mjtWarning.mjWARN_BADQACC)].number:
        raise Bad("the physics became unstable: check that every moving part has some mass and damping")
    speed = float(np.abs(d.qvel).max()) if m.nv else 0.0
    if speed > 20:
        raise Bad(f"parts are still flying around after {SHAKE_S} s (speed {speed:.0f}): check joint "
                  "limits, damping and parts that start inside each other")
    bodies = {b for b in range(m.nbody) if b == root or m.body(b).name.startswith("obj_t__")}
    lo, _ = _bounds(m, d, bodies)
    if lo[2] < -0.03:
        raise Bad("the object sinks into the floor: check its collision shapes")
    if not fixed:
        moved = float(np.linalg.norm(d.xpos[root][:2] - start[:2]))
        if moved > 0.25:
            raise Bad(f"the object doesn't stay put on a flat floor (it moved {100 * moved:.0f} cm): "
                      "check its shape is stable and its parts' masses")


# ------------------------------------------------------------------ inspection (after shake)
# More of what a robot will do to the object, each in a small world of its own, after the ideas
# in Google DeepMind's MuJoCo asset audit (mujoco-audit in google-deepmind/robotics-antigravity-plugin,
# Apache-2.0): every door and drawer opens and closes, a container is really hollow with a closed
# bottom, and nothing falls through a tabletop.
# Each raises Bad with what to fix (sent back to the model like a shake failure).
CONTAINER = re.compile(r"\b(beaker|cup|mug|bowl|bin|tray|basket|bucket|pot|pan|sink|tub|crate|pitcher|jug|"
                       r"vase|planter|colander|dish)s?\b", re.I)


# A floor with 10 cm squares and plain light, for pictures of an object (lookcheck.py).
GRID = ('<asset><texture name="grid" type="2d" builtin="checker" rgb1=".78 .78 .76" rgb2=".6 .6 .58" '
        'width="256" height="256"/><material name="grid" texture="grid" texrepeat="5 5" texuniform="true" '
        'specular="0" reflectance="0"/><texture type="skybox" builtin="gradient" rgb1=".93 .94 .96" '
        'rgb2=".8 .82 .86" width="64" height="64"/></asset><visual><global offwidth="1024" offheight="1024"/>'
        '<headlight ambient=".3 .3 .3" diffuse=".35 .35 .35" specular="0 0 0"/></visual>')


def _world(id_: str, fixed: bool, pos=(0.0, 0.0, 0.001), floor: bool = True, extra: str = "", grid: bool = False):
    """A test world: the object put in as the playground puts it (world._add_mjcf), plus `extra`
    (MJCF worldbody/actuator text); `grid`: the floor drawn in 10 cm squares, lit for pictures.
    Returns (model, data, root body id, the object's body ids)."""
    from . import settings as ST
    from . import world as W
    wb, act = (extra.split("<!--actuators-->") + [""])[:2]
    spec = mujoco.MjSpec.from_string(
        '<mujoco><compiler angle="radian" autolimits="true"/>'
        f'<option {W._xml_attrs(ST.option_attrs(W.OPTION, {}))}/>' + (GRID if grid else "") +
        '<worldbody>' + ('<geom name="floor" type="plane" size="5 5 0.1"' + (' material="grid"' if grid else "")
                         + '/>' if floor else "") +
        ('<light pos="1 -1 3" dir="-.3 .5 -1" directional="true" diffuse=".45 .45 .45" specular="0 0 0"/>' if grid else "") + wb +
        '</worldbody>' + (f"<actuator>{act}</actuator>" if act.strip() else "") + '</mujoco>')
    W._add_mjcf(spec, W.Placed("t", id_, tuple(pos), 0.0), meta(id_), fixed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    root = m.body("obj_t").id
    bodies = {b for b in range(m.nbody) if b == root or m.body(b).name.startswith("obj_t__")}
    return m, d, root, bodies


def _run(m, d, seconds: float, each=None):
    for k in range(int(seconds / m.opt.timestep)):
        if each:
            each(k * m.opt.timestep)
        mujoco.mj_step(m, d)
        if not np.all(np.isfinite(d.qpos)):
            raise Bad("the physics blew up in a test: check masses, joint limits and parts that start "
                      "inside each other")


def _check_moving_parts(id_: str):
    """Every hinge and slide goes from where it starts to its other end and back with a hand's push
    (the object held still, off the floor)."""
    m, d, root, bodies = _world(id_, True, pos=(0, 0, 1.0), floor=False)
    eqs = [e for e in range(m.neq) if m.eq_type[e] == int(mujoco.mjtEq.mjEQ_JOINT)]
    tied = {int(m.eq_obj1id[e]) for e in eqs} | {int(m.eq_obj2id[e]) for e in eqs}
    joints = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in bodies and j not in tied
              and m.jnt_type[j] in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
              and m.jnt_limited[j]]
    joints = [j for j in joints if abs(m.jnt_range[j][1] - m.jnt_range[j][0]) > 0.02
              and m.body_subtreemass[m.jnt_bodyid[j]] >= 0.1]   # not tiny parts (a bottle's cap)
    if not joints:
        return
    start = {j: float(d.qpos[m.jnt_qposadr[j]]) for j in joints}

    def far_end(j):
        lo, hi = m.jnt_range[j]
        return hi if abs(hi - start[j]) >= abs(lo - start[j]) else lo

    def push(j, target, seconds=1.0):
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        lo, hi = m.jnt_range[j]
        b = m.jnt_bodyid[j]
        lever = 1.0
        if m.jnt_type[j] == int(mujoco.mjtJoint.mjJNT_HINGE):   # a long arm needs more turning force
            lever = max(0.1, float(np.linalg.norm(d.subtree_com[b] - d.xanchor[j])))
        f = 2 * 9.81 * m.body_subtreemass[b] * lever + 4 * m.dof_damping[v] * abs(hi - lo) \
            + 2 * m.jnt_stiffness[j] * max(abs(hi), abs(lo)) + 2 * m.dof_frictionloss[v] + 0.05

        band = 0.1 * abs(hi - lo) + 1e-3          # full push until close, then easing off (a hand's PD)
        kp = f / band
        kd = 2 * math.sqrt(kp * max(float(m.dof_M0[v]), 1e-6))

        def each(_t):
            d.qfrc_applied[:] = 0
            err = target - d.qpos[a]
            d.qfrc_applied[v] = float(np.clip(kp * err - kd * d.qvel[v], -f, f))
        _run(m, d, seconds, each)
        d.qfrc_applied[:] = 0

    # Each part is judged where its own push leaves it: a sash, a blind or a lamp arm may sink back
    # when the hand lets go (as the real one does without its counterweight), and that's no fault.
    blocked: dict = {}
    reach: dict = {}
    for rnd in range(2):            # twice over: a door opens before the drawer behind it moves
        for j in joints:
            push(j, far_end(j))
            if rnd:
                blocked[j] = _touching(m, d, j)
                reach[j] = abs(d.qpos[m.jnt_qposadr[j]] - start[j])
    for j in joints:
        travel = abs(far_end(j) - start[j])
        got = reach[j]
        if got < 0.7 * travel:
            raise Bad(f"its moving part '{_short(m.joint(j).name)}' only opens "
                      f"{100 * got / travel:.0f}% of its range when pushed: " + _why(blocked.get(j)))
    for rnd in range(2):
        for j in reversed(joints):
            push(j, start[j])
            if rnd:
                blocked[j] = _touching(m, d, j)
                reach[j] = abs(d.qpos[m.jnt_qposadr[j]] - start[j])
    for j in joints:
        travel = abs(far_end(j) - start[j])
        if reach[j] > 0.3 * travel:
            raise Bad(f"its moving part '{_short(m.joint(j).name)}' doesn't close again after "
                      "opening: " + _why(blocked.get(j), closing=True))


def _short(name: str) -> str:
    return (name or "").split("__", 1)[-1]


def _touching(m, d, j) -> list[tuple[str, str]]:
    """The contacts holding joint j's part back: (its shape, the shape it runs into), named as
    the model named them (MuJoCo's contact list after the push)."""
    b0 = int(m.jnt_bodyid[j])

    def moving(b):
        while b > 0:
            if b == b0:
                return True
            b = int(m.body_parentid[b])
        return False
    out = []
    for c in d.contact[:d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        a, b = moving(int(m.geom_bodyid[g1])), moving(int(m.geom_bodyid[g2]))
        if a == b:
            continue
        mine, other = (g1, g2) if a else (g2, g1)
        pair = (_geom_words(m, mine), _geom_words(m, other))
        if pair not in out:
            out.append(pair)
    return out[:4]


def _geom_words(m, g) -> str:
    """A shape as the model can find it in what it wrote: its name, or (unnamed, given "g7" by
    clean) its kind and the body it is in."""
    n = _short(m.geom(g).name)
    if not re.fullmatch(r"g\d+", n):
        return n
    kind = {0: "plane", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box"}.get(int(m.geom_type[g]), "shape")
    b = _short(m.body(int(m.geom_bodyid[g])).name)
    return f"the {kind} at {' '.join(f'{v:.3f}' for v in m.geom_pos[g])} in body {b}"


def _why(pairs, closing: bool = False) -> str:
    """What blocks a moving part, in words for the model's fix."""
    if pairs:
        hit = "; ".join(f"its shape '{a}' runs into '{b}'" for a, b in pairs)
        return (f"{hit}. Leave 2-3 mm of clearance along its whole path (or move its axis to the edge it "
                "really turns on), or, if those shapes belong together, put them in the same body")
    if closing:
        return ("nothing blocks it, so something pulls it open: check its range starts at the closed place "
                "(joint position 0), and its stiffness and springref")
    return ("nothing touches it, so it is held back by its own settings: lower its damping, frictionloss "
            "or stiffness, check its range, and that a heavy part isn't hung on a long light one")


def _check_hollow(id_: str):
    """A container (by its name) is open at the top, and a small ball dropped in stays inside."""
    d0 = _REG[id_]
    if not CONTAINER.search(d0["label"]):
        return
    m, d, root, bodies = _world(id_, True)
    lo, hi = _bounds(m, d, bodies)
    h = hi[2] - lo[2]
    cx, cy = (lo[:2] + hi[:2]) / 2
    gid = np.array([-1], dtype=np.int32)
    dist = mujoco.mj_ray(m, d, np.array([cx, cy, hi[2] + 0.05]), np.array([0, 0, -1.0]), None, 1, -1, gid)
    depth = (dist - 0.05) if dist >= 0 else h
    if gid[0] >= 0 and m.geom_bodyid[gid[0]] not in bodies:
        depth = h                     # straight through to the floor: caught just below
    if depth < max(0.012, 0.25 * h):
        raise Bad("it should be open and hollow so things fit inside it, but from above it's solid: build "
                  "it from a base and thin walls, open at the top")
    if gid[0] < 0 or m.geom_bodyid[gid[0]] not in bodies:
        raise Bad("it should hold things, but it has no bottom: from above you look straight through it to "
                  "the floor; give it a closed bottom")


def _check_drop(id_: str):
    """A loose thing dropped 40 cm onto a 2 cm tabletop (as stiff as the playground's furniture) stays on
    top (doesn't pass through)."""
    d0 = _REG[id_]
    if d0["fixed"]:
        return
    half = max(0.6, 0.6 * max(d0["size"][:2]) + 0.1)     # a top wider than the thing (a duvet, a rug)
    m, d, root, bodies = _world(id_, False, pos=(0, 0, 0.92), extra=(
        f'<geom name="slab" type="box" pos="0 0 0.5" size="{half:.3f} {half:.3f} 0.01" solref="0.005 1"/>'))
    _run(m, d, 1.2)
    lo, hi = _bounds(m, d, bodies)
    c = d.xpos[root]
    if abs(c[0]) < half and abs(c[1]) < half and lo[2] < 0.49 and hi[2] < 0.6:
        raise Bad("dropped onto a tabletop it passes through it: its collision shapes are too thin; give "
                  "walls and bases at least 3 mm of thickness")


def inspect(id_: str) -> None:
    """The robot's-eye checks above, in turn (after shake). Raises Bad with what to fix."""
    _check_moving_parts(id_)
    _check_hollow(id_)
    _check_drop(id_)
