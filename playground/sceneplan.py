"""The scene plan: what photo-to-scene and prompt-to-scene share (playground/photoscene.py,
playground/scenegen.py). Both turn their input into a plan: each object with its size, place,
facing, looks and moving parts (for a photo also where it is in the photo, and where the camera
stood). The plan's objects are then built, physics-tested and put down the same way, furniture is
snapped flush to the walls, and the scene is checked and fixed in rounds.

Here: the plan's format (parse_plan, parse_camera), sharing the plan out between builders
(split_items), close-ups of a photo for the builders (crops) and snapping to walls
(snap_to_walls).
"""
from __future__ import annotations

import base64
import io
import math
import re

MAX_ITEMS = 150               # objects in one plan, copies included (12 chairs = 1 made + 11 copies)
_ATTR = re.compile(r'(\w+)\s*=\s*"([^"]*)"')


CAMERA = {"height": 1.6, "pitch": -12.0, "fov": 70.0}     # when the model gives none


def parse_camera(text: str) -> dict:
    """Where the photo was taken from, as the model estimated it on its <scene> (or <plan>) tag:
    height (m), pitch (degrees, down < 0) and horizontal field of view (degrees), looking along +y
    from the room frame's origin. Out-of-range values fall back to CAMERA."""
    m = re.search(r"<(?:scene|plan)\b([^>]*)>", text or "")
    at = dict(_ATTR.findall(m.group(1))) if m else {}
    out = dict(CAMERA)
    for k, lo, hi in (("height", 0.2, 6.0), ("pitch", -89.0, 45.0), ("fov", 20.0, 150.0)):
        try:
            v = float(at.get(f"camera_{k}", ""))
        except ValueError:
            continue
        if math.isfinite(v) and lo <= v <= hi:
            out[k] = v
    return out


_ITEM = re.compile(r"<item\b([^>]*?)/?>", re.S)


def parse_plan(text: str) -> tuple[str, list[dict], str]:
    """(title, items, the plan's text) from a planning answer."""
    m = re.search(r"<plan\b([^>]*)>(.*?)(</plan>|$)", text, re.S)
    if not m:
        return "", [], ""
    title = dict(_ATTR.findall(m.group(1))).get("title", "").strip()[:60]
    items = [dict(_ATTR.findall(a)) for a in _ITEM.findall(m.group(2))]
    items = [i for i in items if i.get("name")][:MAX_ITEMS]
    by_name = {i["name"]: i for i in items}
    for i in items:                     # a copy takes what it doesn't say from the one it copies
        src = by_name.get(i.get("same_as", ""))
        if src is None or src is i or src.get("same_as"):
            i.pop("same_as", None)
        else:
            for k in ("kind", "w", "d", "h", "looks", "moves"):
                i.setdefault(k, src.get(k, ""))
    return title, items, m.group(0)


def originals(items: list[dict]) -> list[dict]:
    """The plan's items that are made (not copies of another item)."""
    return [i for i in items if not i.get("same_as")]


def split_items(items: list[dict], per: int = 3, most: int = 14) -> list[list[dict]]:
    """The plan's items shared out between `per`-object builders (at most `most`), big and small
    mixed so each takes about as long."""
    n = max(1, min(most, math.ceil(len(items) / per)))
    big = sorted(items, key=lambda i: -(_f(i.get("w")) * _f(i.get("d")) * _f(i.get("h"))))
    return [g for g in (big[k::n] for k in range(n)) if g]


def parts_on(items: list[dict], name: str, margin: float = 0.08) -> list[str]:
    """Names of the other plan items standing on or set into item `name` (their centre inside its
    footprint): they are built as separate objects, so its builder and look check must leave them out."""
    me = next((i for i in items if i.get("name") == name), None)
    if not me or is_floor(name):
        return []
    x, y, yaw = _f(me.get("x")), _f(me.get("y")), math.radians(_f(me.get("yaw")))
    hw, hd = _f(me.get("w")) / 2 + margin, _f(me.get("d")) / 2 + margin
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for i in items:
        if i is me or not i.get("name"):
            continue
        dx, dy = _f(i.get("x")) - x, _f(i.get("y")) - y
        u, v = c * dx + s * dy, -s * dx + c * dy
        small = max(_f(i.get("w")), _f(i.get("d"))) <= max(hw, hd) * 2 and _f(i.get("h")) < _f(me.get("h")) + 1
        above = _f(i.get("z")) >= _f(me.get("z")) + 0.5 * _f(me.get("h"))
        if abs(u) <= hw and abs(v) <= hd and small and above and not re.search(r"\bwall", i["name"], re.I):
            out.append(i["name"])
    return out


def is_floor(name: str) -> bool:
    """The floor piece a photo's scene builds (its own wood, tiles or carpet under everything)."""
    return bool(re.match(r"\s*floor\b", name or "", re.I))


def _f(v) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else 0.0
    except (TypeError, ValueError):
        return 0.0


def crops(photo: bytes, group: list[dict], px: int = 768) -> list[dict]:
    """Close-ups of plan items' boxes in a photo (box = left top right bottom, fractions), as
content blocks to put after the words."""
    import io
    from PIL import Image
    out = []
    try:
        im = Image.open(io.BytesIO(photo)).convert("RGB")
    except Exception:  # noqa: BLE001
        return out
    W, H = im.size
    for i in group:
        try:
            x0, y0, x1, y1 = (float(v) for v in str(i.get("box") or "").replace(",", " ").split())
        except ValueError:
            continue
        x0, x1 = sorted((max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))))
        y0, y1 = sorted((max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))))
        if x1 - x0 < 0.02 or y1 - y0 < 0.02 or (x1 - x0) * (y1 - y0) > 0.8:
            continue
        mx, my = 0.06 * (x1 - x0) + 0.01, 0.06 * (y1 - y0) + 0.01
        c = im.crop((int(W * max(0, x0 - mx)), int(H * max(0, y0 - my)), int(W * min(1, x1 + mx)), int(H * min(1, y1 + my))))
        c.thumbnail((px, px))
        buf = io.BytesIO()
        c.save(buf, format="JPEG", quality=88)
        out.append({"type": "text", "text": f"Close-up of the photo: {i['name']}."})
        out.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": base64.b64encode(buf.getvalue()).decode()}})
    return out



# ------------------------------------------------------------------ snapping to walls
SNAP_DIST = 0.35              # m: furniture whose back is this close to a wall goes flush against it
SNAP_TURN = 15.0              # degrees: ... when it is turned within this much of facing out of the wall
_NOT_SNAPPED = re.compile(r"\bwindow|\bdoorway|^door\b|\bcolumn|\bpillar|^floor\b|\brug\b|\bcarpet", re.I)


def snap_to_walls(objs: list[dict]) -> int:
    """Furniture standing just off a wall goes flush against it, facing straight out of it (as
    SceneSmith's snap does): the model's measuring from a photo or a plan leaves gaps and skews
    that a real kitchen or lab doesn't have. Room frame, in place on `objs` (each with x, y, yaw
    in radians, size = the built object's width, depth, height); walls are the objects named
    "Wall ...". Returns how many moved."""
    walls = [o for o in objs if o["name"].lower().startswith("wall")]
    moved = 0
    for o in objs:
        if o in walls or not o.get("fixed", o.get("kind") != "loose") or _NOT_SNAPPED.search(o["name"]):
            continue
        w, d = float(o["size"][0]), float(o["size"][1])
        best = None
        for wl in walls:
            th = wl["yaw"]
            n = (math.sin(th), -math.cos(th))           # the wall's front, its -y turned by its yaw
            cx, cy = wl["x"], wl["y"]
            if n[0] * (0 - cx) + n[1] * (0 - cy) < 0:   # the room's side is the camera's side
                n = (-n[0], -n[1])
            t = (-n[1], n[0])
            along = (o["x"] - cx) * t[0] + (o["y"] - cy) * t[1]
            if abs(along) > float(wl["size"][0]) / 2 + 0.1:
                continue                               # not in front of this wall
            f = (math.sin(o["yaw"]), -math.cos(o["yaw"]))
            turn = math.degrees(math.acos(max(-1.0, min(1.0, f[0] * n[0] + f[1] * n[1]))))
            if turn > SNAP_TURN:
                continue
            face = (o["x"] - cx) * n[0] + (o["y"] - cy) * n[1] - float(wl["size"][1]) / 2
            gap = face - d / 2
            if -0.05 <= gap <= SNAP_DIST and (best is None or gap < best[0]):
                best = (gap, n)
        if best is not None:
            gap, n = best
            dx, dy = -n[0] * (gap - 0.004), -n[1] * (gap - 0.004)
            on_top = [x for x in objs if x is not o and x not in walls and x.get("z", 0) > o.get("z", 0) + 0.05
                      and _inside(x["x"], x["y"], o)]
            o["x"] += dx
            o["y"] += dy
            o["yaw"] = math.atan2(n[0], -n[1])          # front straight out of the wall
            for x in on_top:                           # what stands on it goes with it
                x["x"] += dx
                x["y"] += dy
            moved += 1
    return moved


def _inside(x: float, y: float, o: dict) -> bool:
    """Whether (x, y) is over o's footprint (its size turned by its yaw)."""
    c, s_ = math.cos(-o["yaw"]), math.sin(-o["yaw"])
    lx, ly = (x - o["x"]) * c - (y - o["y"]) * s_, (x - o["x"]) * s_ + (y - o["y"]) * c
    return abs(lx) <= float(o["size"][0]) / 2 and abs(ly) <= float(o["size"][1]) / 2
