"""Look-check: the model looks at pictures of what it built and fixes what looks wrong.

Level 1, each AI-made object (after it passes its physics tests, photoscene.PhotoBuild._make):
it is drawn in MuJoCo from the front, the side, above and a front corner (and once more with
every door and drawer open) on a floor of 10 cm squares. The model scores it out of 10 against
the real thing and, below GOOD, writes a fixed version. That goes through the same physics
tests, is drawn and scored again, up to OBJECT_FIXES times. The best-scoring version that passed
its tests is kept, so a fix never makes an object worse.

Level 2, the finished scene (scenegen.Build and photoscene.PhotoBuild, after everything is put
down): it is drawn from above, from a front corner and at each robot's table. The model scores
it against the request and answers with small edits (move, turn, remove, add) that our code puts
down with the same drop check as drag and drop. Up to SCENE_ROUNDS rounds; a round that scores
lower than the scene before it is undone.

Every connection takes the pictures (photoscene.ask_stream: Anthropic and OpenAI API keys, Codex
on a ChatGPT sign-in). The pictures are only for building: nothing here reaches the
robot's AI.
"""
from __future__ import annotations

import io
import json
import math
import re
import threading

import mujoco
from PIL import Image

from . import sceneplan as SP
from . import aimade as AI
from . import catalog

LOOK = True             # the look check on (off: built as before, with physics tests only)
GOOD = 8                 # a score (out of 10) that needs no fixing
OBJECT_FIXES = 2         # fixes one object may get from what the model sees
SCENE_ROUNDS = 2         # rounds of edits a whole scene may get
MAX_EDITS = 12           # edits in one round
VIEW_PX = 512
SCENE_VIEWS_MAX = 5

_render_lock = threading.Lock()      # one offscreen picture at a time (cheap, and safe on every GL)


# ------------------------------------------------------------------ pictures
def _jpeg(img) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _cam(lookat, distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = float(distance), float(azimuth), float(elevation)
    return c


def _shoot(m, d, cams, px: int = VIEW_PX) -> list[bytes]:
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, px)
    m.vis.global_.offheight = max(m.vis.global_.offheight, px)
    with _render_lock:
        r = mujoco.Renderer(m, px, px)
        try:
            out = []
            for c in cams:
                r.update_scene(d, camera=c)
                out.append(_jpeg(r.render()))
            return out
        finally:
            r.close()


def object_views(id_: str) -> list[tuple[str, bytes]]:
    """An AI-made object (registered with aimade) from four sides on a 10 cm grid, and with its
    moving parts open when it has any: [(what the picture shows, JPEG)]."""
    m, d, root, bodies = AI._world(id_, True, grid=True)
    lo, hi = AI._bounds(m, d, bodies)
    c = (lo + hi) / 2
    span = float(max(hi - lo))
    dist = max(0.3, 1.7 * span + 0.1)
    # The object's front faces -y: the camera stands at -y looking along +y (azimuth 90).
    views = [("front", 90, -12), ("right side", 180, -12), ("from above", 90, -89.5), ("front-right corner", 135, -30)]
    cams = [_cam(c, dist, az, el) for _, az, el in views]
    pics = list(zip([v[0] for v in views], _shoot(m, d, cams)))
    moving = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) in bodies and m.jnt_limited[j]
              and m.jnt_type[j] in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
    if moving:
        for j in moving:              # each part at the end of its range furthest from where it starts
            a = m.jnt_qposadr[j]
            lo_j, hi_j = m.jnt_range[j]
            d.qpos[a] = hi_j if abs(hi_j - d.qpos[a]) >= abs(lo_j - d.qpos[a]) else lo_j
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        pics.append(("front-right corner, every moving part opened", _shoot(m, d, [cams[3]])[0]))
    return pics


def scene_views(sim, focus: list[tuple[float, float]], stations: list) -> list[tuple[str, bytes]]:
    """The scene around the points in `focus` (x, y) from above (+x to the right, +y up the
    picture), from a front corner, and at up to three robots' tables."""
    with sim.lock:
        m = sim.m
        d = mujoco.MjData(m)
        d.qpos[:] = sim.d.qpos
    mujoco.mj_forward(m, d)
    xs = [p[0] for p in focus] or [0.0]
    ys = [p[1] for p in focus] or [0.0]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    views = [("from above (+x to the right, +y up the picture)", _cam((cx, cy, 0.4), 1.25 * span + 1.2, 90, -89.5)),
             ("from the front-left corner", _cam((cx, cy, 0.5), 1.1 * span + 1.6, 125, -32))]
    for st in stations[:SCENE_VIEWS_MAX - 2]:
        v = sim.station_view(st)
        views.append((f"close up: {st.name}'s table", _cam(v["lookat"], v["distance"] * 0.8, v["azimuth"], v["elevation"])))
    return list(zip([v[0] for v in views], _shoot(m, d, [v[1] for v in views])))


def photo_view(sim, camera: dict, offset, width: int = 768, aspect: float = 1.5, opened_uids=()) -> bytes:
    """The scene drawn from where the photo was taken (photoscene.parse_camera: height, pitch and
    horizontal field of view, looking along +y from the room frame's origin, which went down at
    `offset`). `opened_uids`: these objects' doors, drawers and lids drawn at the far end of their
    range. A JPEG `width` wide, `aspect` = the photo's width / height."""
    with sim.lock:
        m = sim.m
        d = mujoco.MjData(m)
        d.qpos[:] = sim.d.qpos
    for u in opened_uids:
        pre = f"obj_{u}__"
        for j in range(m.njnt):
            b = int(m.jnt_bodyid[j])
            if not (m.body(b).name.startswith(pre) and m.jnt_limited[j]
                    and m.jnt_type[j] in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))):
                continue
            a = m.jnt_qposadr[j]
            lo, hi = m.jnt_range[j]
            d.qpos[a] = hi if abs(hi - d.qpos[a]) >= abs(lo - d.qpos[a]) else lo
    mujoco.mj_forward(m, d)
    h = max(16, int(round(width / max(0.3, aspect))))
    fovx = math.radians(float(camera["fov"]))
    fovy = math.degrees(2 * math.atan(math.tan(fovx / 2) / max(0.3, aspect)))
    pitch = float(camera["pitch"])
    eye = (float(offset[0]), float(offset[1]), float(camera["height"]))
    dist = 1.0
    fwd = (0.0, math.cos(math.radians(pitch)), math.sin(math.radians(pitch)))
    cam = _cam(tuple(e + dist * f for e, f in zip(eye, fwd)), dist, 90, pitch)
    with _render_lock:
        old = (m.vis.global_.fovy, m.vis.global_.offwidth, m.vis.global_.offheight)
        try:
            m.vis.global_.fovy = fovy
            m.vis.global_.offwidth, m.vis.global_.offheight = max(old[1], width), max(old[2], h)
            r = mujoco.Renderer(m, h, width)
            try:
                r.update_scene(d, camera=cam)
                return _jpeg(r.render())
            finally:
                r.close()
        finally:
            m.vis.global_.fovy = old[0]


def images(pics) -> list[dict]:
    """Pictures as content blocks for photoscene.ask_stream (each named in a text block before it)."""
    import base64
    out = []
    for k, (what, jpg) in enumerate(pics, 1):
        out.append({"type": "text", "text": f"Rendered picture {k} of {len(pics)}: {what}."})
        out.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": base64.b64encode(jpg).decode()}})
    return out


# ------------------------------------------------------------------ reading answers
def parse_score(text: str) -> int | None:
    m = re.search(r"SCORE\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:/|out of)?\s*10", text or "", re.I)
    if not m:
        return None
    return max(0, min(10, round(float(m.group(1)))))


def _problems(text: str) -> str:
    """The model's list of what's wrong, short (for the progress panel)."""
    t = re.sub(r"SCORE\s*[:=][^\n]*\n?", "", text or "", flags=re.I)
    t = t.split("<object")[0].split("```")[0].strip()
    return " ".join(t.split())[:300]


# ------------------------------------------------------------------ level 1: one object
LOOK_OBJECT = """LOOK CHECK. These pictures show your object "{name}" as MuJoCo draws it, standing on a floor \
of 10 cm squares. It measures {w} x {dp} x {h} cm (width x depth x height) and weighs {kg} kg.{scene}

Judge it as a sim-ready model of a real {name}: shape and proportions, real-world size, every part \
where it belongs, colours, and moving parts that open the right way (the picture marked "opened" shows \
every door, drawer and lid at the far end of its range). Its front should face the first picture.

Answer with one line first: SCORE: n/10. Then list what is wrong, most important first, in a few short lines.
{tail}

Here is what you wrote:
{block}"""

FIX_TAIL = ("If the score is {good} or more, stop there. Otherwise, after the list, write a fixed version of "
            "this one object: one <object> element in the same format (same name and kind), and nothing after it.")
SCORE_TAIL = "Only score it and list what's wrong: don't write a new version."


def look_object(b, o: dict, ok: dict) -> dict:
    """Level 1 for one object that passed its physics tests (`ok`, from PhotoBuild._make): look,
    fix, look again, up to OBJECT_FIXES fixes. Returns the best version that passed its tests.
    `b` is the build (SG.Build or PS.PhotoBuild): it asks the model and shows progress."""
    from . import photoscene as PS
    best, best_score = ok, None
    cur_o, cur_ok = o, ok
    scene = getattr(b, "prompt", "") or getattr(b, "note", "")
    scene_line = f"\nIt is for this scene: {scene[:300]}" if scene else ""
    on = SP.parts_on(getattr(b, "plan_items", None) or [], o["name"])
    if on:
        scene_line += ("\nThese stand on, in or above it and are separate objects, so it must NOT include them "
                       "(leave their space): " + ", ".join(on) + ".")
    fixes = 0
    while not b.stop:
        last = fixes >= OBJECT_FIXES
        try:
            pics = object_views(cur_ok["item"])
        except Exception as e:  # noqa: BLE001      no pictures here (no GL): the check is skipped
            print("look check: no pictures of", o["name"], e)
            return best
        sz = cur_ok["size"]
        text = LOOK_OBJECT.format(name=o["name"], w=round(100 * sz[0]), dp=round(100 * sz[1]), h=round(100 * sz[2]),
                                  kg=round(AI.meta(cur_ok["item"])["mass"], 2) if AI.meta(cur_ok["item"]) else "?",
                                  scene=scene_line, block=cur_o.get("block", "")[:20000],
                                  tail=SCORE_TAIL if last else FIX_TAIL.format(good=GOOD))
        b._think(f"\n\n**Looking at the {o['name'].lower()}**")
        try:
            ans = b._ask(text, "medium", images=images(pics))
        except Exception as e:  # noqa: BLE001      the look is extra: a failed one keeps what passed
            print("look check failed for", o["name"], e)
            return best
        score = parse_score(ans)
        _note(b, o["name"], score, _problems(ans), pics)
        if score is None:
            return best
        if best_score is None or score > best_score:
            best, best_score = cur_ok, score
        elif cur_ok is not best:
            b._think(f"\n\n**Kept the earlier {o['name'].lower()}**: the fix scored {score}/10, lower than {best_score}/10")
        if score >= GOOD or last:
            break
        objs = PS.parse_scene(ans)[1]
        if not objs or not objs[0]["xml"]:
            break
        f = objs[0]
        new_o = {**cur_o, "xml": f["xml"], "block": f["block"], "kind": f["kind"] or cur_o["kind"]}
        fixes += 1
        b._think(f"\n\n**Fixing the {o['name'].lower()}** from what it looks like (scored {score}/10)")
        tested = _tested(b, new_o)
        if tested is None:
            b._think(f"\n\n**Kept the {o['name'].lower()}** that passed: the fix failed its physics test")
            break
        cur_o, cur_ok = new_o, tested
    if best_score is not None:
        b._think(f"\n\n**{o['name']} looks {best_score}/10**")
    return best


def _tested(b, o: dict) -> dict | None:
    """A fixed version through the same checks as a new object (no fixing round of its own)."""
    try:
        xml = AI.clean(o["xml"])
        size, frame, mass = AI.measure(xml)
        fixed = o["kind"] != "loose"
        uid = AI.register(o["name"], xml, fixed, size, frame, mass)
        AI.shake(uid)
        AI.inspect(uid)
    except AI.Bad:
        return None
    except Exception as e:  # noqa: BLE001
        print("look check: the fix didn't load:", e)
        return None
    return {**o, "item": uid, "fixed": fixed, "size": size}


def _note(b, name: str, score, problems: str, pics):
    """What the look found, for the progress panel: the last pictures and scores."""
    looks = getattr(b, "looks", None)
    if looks is None:
        looks = b.looks = []
    looks.append({"name": name, "score": score, "problems": problems})
    del looks[:-40]
    if pics:                         # a small copy of one picture, for the panel to show
        try:
            import base64
            im = Image.open(io.BytesIO(pics[0][1]))
            im.thumbnail((220, 220))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=70)
            b.look_pic = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------------ level 2: the whole scene
LOOK_SCENE = """LOOK CHECK OF THE WHOLE SCENE. The request was: {request}

These pictures show the scene as built in MuJoCo. Positions below are in cm from the scene's middle \
(+x to the right and +y up the picture taken from above); z is the height of an object's bottom.

Robots (they stay where they are):
{robots}

Furniture (it stays where it is):
{furniture}

Loose objects (you may move, turn or remove these):
{objects}

Things you may add (library ids): {addable}

Judge it against the request: does it look like the place asked for, is everything a sensible size, \
on a sensible surface, facing the right way, and within reach of the robot that needs it? Look for \
things floating, sunk, overlapping, crowded together, or missing.

Answer with one line first: SCORE: n/10. Then a few short lines on what is wrong.
{tail}"""

EDIT_TAIL = """If the score is {good} or more, stop there. Otherwise end with the edits as JSON, at most {n}, \
and nothing after it:
```json
{{"edits": [
  {{"do": "move", "id": "o3", "x": 12, "y": -40, "z": 76}},
  {{"do": "turn", "id": "o3", "deg": 90}},
  {{"do": "remove", "id": "o5"}},
  {{"do": "add", "item": "<a library id from the list>", "x": 30, "y": 5, "deg": 0}}
]}}
```
"move" puts an object's middle at (x, y) on a surface there; "z" (optional, cm) is the height of the \
surface you mean, such as a worktop under a shelf or a robot's table top: without it the object lands \
on the highest surface at (x, y). "add" takes "z" too. "turn" turns an object where it stands to face \
deg (0 = its front towards -y, counter-clockwise from above)."""


def look_scene(b, focus_uids: list[str], addable: list[str]) -> None:
    """Level 2 for a built scene. `b` is the build (its stations, objects, prompt), `focus_uids`
    the things it put down, `addable` the catalog ids the model may add more of."""
    s = b.sim
    before = None
    snap, snap_objects = None, list(b.objects)
    dropped: list[str] = []
    for rnd in range(SCENE_ROUNDS + 1):
        if b.stop:
            return
        last = rnd == SCENE_ROUNDS
        ids, mid = _describe(b, focus_uids)
        if not ids and not b.stations:
            return
        stations = [s.station(u) for u in b.stations if s.station(u) is not None]
        try:
            pics = scene_views(s, [v["at"] for v in ids.values()] + [tuple(st.pos[:2]) for st in stations], stations)
        except Exception as e:  # noqa: BLE001
            print("look check: no pictures of the scene", e)
            return
        text = LOOK_SCENE.format(request=(getattr(b, "prompt", "") or "rebuild the place in the photo")[:1500],
                                 robots=_lines(b, "robot", ids, mid) or "(none)",
                                 furniture=_lines(b, "furniture", ids, mid) or "(none)",
                                 objects=_lines(b, "object", ids, mid) or "(none)",
                                 addable=", ".join(addable[:40]) or "(none)",
                                 tail=SCORE_TAIL if last else EDIT_TAIL.format(good=GOOD, n=MAX_EDITS))
        if dropped:
            text += ("\n\nLast round, these edits didn't fit and weren't made:\n"
                     + "\n".join(f"- {w}" for w in dropped[:MAX_EDITS]))
        b._think("\n\n**Looking at the whole scene**")
        try:
            ans = b._ask(text, "medium", images=images(pics))
        except Exception as e:  # noqa: BLE001
            print("look check of the scene failed:", e)
            return
        score = parse_score(ans)
        _note(b, "the whole scene", score, _problems(ans), pics)
        if score is None:
            return
        if before is not None and score < before:
            b._think(f"\n\n**Put the scene back**: the edits scored {score}/10, lower than {before}/10")
            s.restore_scene(snap)
            b.objects[:] = snap_objects
            return
        if score >= GOOD or last:
            b._think(f"\n\n**The scene looks {score}/10**")
            return
        edits = parse_edits(ans)
        if not edits:
            return
        before, snap, snap_objects = score, s.scene_state(), list(b.objects)
        dropped = []
        done = apply_edits(b, edits, ids, mid, set(addable), dropped)
        b._think(f"\n\n**Changed the scene** ({done} of {len(edits)} edits fit), scored {score}/10 before"
                 + "".join(f"\n- left out: {w}" for w in dropped))
        if not done and not dropped:
            return
        focus_uids = [u for u in focus_uids if s.find(u) is not None] + \
            [u for u in b.objects if u not in focus_uids]


# ------------------------------------------------------------------ level 3: the scene against the photo
PHOTO_ROUNDS = 3         # rounds of comparing the scene, drawn from the photo's camera, with the photo
MAX_NEW = 8              # objects one round may add (each made and tested like the first ones)

LOOK_PHOTO = """COMPARE WITH THE PHOTO. The first picture is the photo. After these words come pictures of \
the scene you built, drawn in MuJoCo from where you estimated the photo was taken (camera {cam_h:.2f} m up, \
pitch {cam_p:.0f} degrees, horizontal field of view {cam_f:.0f} degrees, looking along +y from the room \
frame's origin), once as it stands and once with every door, drawer and lid opened, then from above.

The scene, in your room frame (metres; x, y = the middle of the footprint, z = the bottom's height, yaw in \
degrees, size = width x depth x height):
{objects}

Compare the drawing from the photo's camera with the photo, thing by thing: is every object in the photo \
there, in the same place, the same size, the same colour and turned the same way? Are the walls, windows \
and the big furniture where the photo has them? Do the doors, drawers and sashes the photo shows exist and \
open (second drawing)? If the whole drawing is shifted, tilted or zoomed against the photo while the \
objects sit right relative to each other, the camera estimate is off: fix the camera, not the objects.

Answer with one line first: SCORE: n/10 (10 = the drawing could pass for the photo). Then the problems, most \
important first, in a few short lines.
{tail}"""

PHOTO_TAIL = """If the score is {good} or more, stop there. Otherwise end with the changes. First the edits as JSON \
(at most {n}), in the room frame:
```json
{{"edits": [
  {{"do": "move", "id": "o3", "x": 1.20, "y": 3.40, "z": 0, "yaw": 90}},
  {{"do": "remove", "id": "o5"}},
  {{"do": "camera", "height": 1.5, "pitch": -12, "fov": 75}}
]}}
```
"move" puts an object at x, y (z and yaw optional, else as they are). To rebuild an object that is wrong in \
shape, size or moving parts, "remove" it and write it again below. Then, for things that are missing or \
rebuilt (at most {new}), write them as <object> elements in the same format as before, with their room-frame \
x, y, z and yaw, inside <scene title="additions" objects="k"> ... </scene>, and nothing after it."""


def _room_lines(b, uids) -> tuple[dict, str]:
    s, (ox, oy) = b.sim, b.offset
    ids, rows = {}, []
    for k, u in enumerate(uids, 1):
        p = s.find(u)
        if p is None:
            continue
        sz = catalog.meta(p.item)["size"]
        key = f"o{k}"
        ids[key] = u
        rows.append(f"- {key}: {catalog.item(p.item)['label']} ({'fixed' if catalog.item(p.item)['fixed'] else 'loose'}) "
                    f"at x {p.pos[0] - ox:.2f}, y {p.pos[1] - oy:.2f}, z {p.pos[2]:.2f}, "
                    f"yaw {math.degrees(p.yaw):.0f}, size {sz[0]:.2f} x {sz[1]:.2f} x {sz[2]:.2f}")
    return ids, "\n".join(rows)


def photo_pics(b, uids) -> list[tuple[str, bytes]]:
    aspect = 1.5
    try:
        im = Image.open(io.BytesIO(b.photo))
        aspect = im.width / im.height
    except Exception:  # noqa: BLE001
        pass
    pics = [("the scene from the photo's camera", photo_view(b.sim, b.camera, b.offset, 1024, aspect)),
            ("the same, every door, drawer and lid opened",
             photo_view(b.sim, b.camera, b.offset, 1024, aspect, opened_uids=uids))]
    focus = [tuple(b.sim.find(u).pos[:2]) for u in uids if b.sim.find(u) is not None]
    return pics + scene_views(b.sim, focus, [])[:1]


def look_photo(b, land=None) -> None:
    """Level 3 for a scene from a photo (photoscene.PhotoBuild): the scene drawn from the photo's
    camera next to the photo; the model moves, removes, rebuilds and adds objects (furniture too,
    since nearly everything in a photo of a room is furniture) and corrects its camera estimate.
    Up to PHOTO_ROUNDS rounds; a round that scores lower than the scene before it is undone.
    `land()`: called after each round of changes that scored at least as well as the best before it
    (photoscene.PhotoBuild._land: polishing on a copy, this puts it into the live scene)."""
    from . import photoscene as PS
    s = b.sim
    best = None                      # (score, scene state, objects, camera)
    for rnd in range(PHOTO_ROUNDS + 1):
        if b.stop:
            return
        last = rnd == PHOTO_ROUNDS
        uids = [u for u in b.objects if s.find(u) is not None]
        ids, rows = _room_lines(b, uids)
        try:
            pics = photo_pics(b, uids)
        except Exception as e:  # noqa: BLE001
            print("look check: no pictures from the photo's camera", e)
            return
        cam = b.camera
        text = LOOK_PHOTO.format(cam_h=cam["height"], cam_p=cam["pitch"], cam_f=cam["fov"], objects=rows or "(none)",
                                 tail=SCORE_TAIL if last else PHOTO_TAIL.format(good=GOOD + 1, n=3 * MAX_EDITS, new=MAX_NEW))
        b._think("\n\n**Comparing the scene with the photo**")
        try:
            ans = b._ask(text, "high", images=images(pics))
        except Exception as e:  # noqa: BLE001
            print("look check against the photo failed:", e)
            return
        score = parse_score(ans)
        _note(b, "the scene against the photo", score, _problems(ans), pics)
        if score is None:
            return
        b.photo_scores = getattr(b, "photo_scores", []) + [score]
        if best is not None and score < best[0]:
            b._think(f"\n\n**Put the scene back**: the changes scored {score}/10, lower than {best[0]}/10")
            s.restore_scene(best[1])
            b.objects[:] = best[2]
            b.camera = best[3]
            return
        best = (score, s.scene_state(), list(b.objects), dict(b.camera))
        if rnd and land is not None:
            land()
            if b.stop:
                return
        if score >= GOOD + 1 or last:
            b._think(f"\n\n**The scene against the photo: {score}/10**")
            return
        done = _photo_edits(b, ans, ids)
        b._think(f"\n\n**Changed the scene** ({done} changes), scored {score}/10 before")
        if not done:
            return


def _photo_edits(b, ans: str, ids: dict) -> int:
    from . import photoscene as PS
    s, (ox, oy) = b.sim, b.offset
    done = 0
    body = ans.split("<scene")[0]
    for e in parse_edits(body) + _camera_edits(body):
        try:
            if e["do"] == "camera":
                for k, lo, hi in (("height", 0.2, 6.0), ("pitch", -89.0, 45.0), ("fov", 20.0, 150.0)):
                    v = _num(e.get(k), b.camera[k])
                    if lo <= v <= hi:
                        b.camera[k] = v
                done += 1
                continue
            u = ids.get(str(e.get("id") or ""))
            if u is None or s.find(u) is None:
                continue
            if e["do"] == "remove":
                s.remove(u)
                if u in b.objects:
                    b.objects.remove(u)
                done += 1
            elif e["do"] in ("move", "turn"):
                p = s.find(u)
                x = ox + _num(e.get("x"), p.pos[0] - ox)
                y = oy + _num(e.get("y"), p.pos[1] - oy)
                yaw = math.radians(_num(e.get("yaw", e.get("deg")), math.degrees(p.yaw)))
                if catalog.item(p.item)["fixed"]:
                    z = max(0.0, _num(e.get("z"), p.pos[2]))
                    s.move(u, (x, y, z), yaw)
                else:
                    spot, _ = _fit(s, p.item, x, y, yaw, None, u)
                    if not spot:
                        continue
                    s.move(u, spot["pos"], yaw)
                done += 1
        except Exception as ex:  # noqa: BLE001
            print("look check: an edit against the photo didn't fit:", e, ex)
    if "<scene" in ans:
        new = PS.parse_scene(ans[ans.find("<scene"):])[1][:MAX_NEW]
        for o in new:
            if b.stop:
                break
            got = b._make(o, look=False)
            if got:
                for u in _same_spot(b, got):    # a rebuilt object whose old one wasn't removed
                    s.remove(u)
                    b.objects.remove(u)
                had = len(b.objects)
                b._put(got, b.offset)
                done += len(b.objects) > had
    return done


def _same_spot(b, o: dict) -> list[str]:
    """The scene's objects standing where the new object `o` goes, at about its size: the model
    rebuilt them without removing the old ones, so the new one replaces them (no two copies of a
    fume hood inside each other)."""
    s, (ox, oy) = b.sim, b.offset
    x, y, z = o["x"] + ox, o["y"] + oy, o["z"]
    w, d, h = (float(v) for v in o["size"])
    out = []
    for u in list(b.objects):
        p = s.find(u)
        meta = AI.meta(p.item) if p is not None and AI.is_ai(p.item) else None
        if not meta:
            continue
        pw, pd, ph = (float(v) for v in meta["size"])
        near = math.hypot(p.pos[0] - x, p.pos[1] - y) < 0.25 * min(w, d, pw, pd) + 0.03
        alike = all(abs(a - c) <= 0.3 * max(a, c) for a, c in ((max(w, d), max(pw, pd)), (min(w, d), min(pw, pd)), (h, ph)))
        if near and alike and abs(p.pos[2] - z) < 0.3 * max(h, ph):
            out.append(u)
    return out


def _camera_edits(text: str) -> list[dict]:
    """parse_edits keeps move/turn/remove/add only: the camera edit, read on its own."""
    f = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.S)
    try:
        got = json.loads(f[-1]).get("edits") or [] if f else []
    except (ValueError, AttributeError):
        return []
    return [e for e in got if isinstance(e, dict) and e.get("do") == "camera"][:1]


def _describe(b, uids):
    """id ("r1", "f2", "o3") -> {"uid", "kind", "label", "at" (x, y) world}, and the scene's middle."""
    s = b.sim
    out = {}
    for k, u in enumerate(b.stations, 1):
        st = s.station(u)
        if st is not None:
            top = "" if st.bare else f", its table top at z {100 * st.top:.0f}"
            out[f"r{k}"] = {"uid": u, "kind": "robot", "label": f"{st.name} ({st.robot}){top}", "at": tuple(st.pos[:2]),
                            "z": 0.0}
    nf = no = 0
    for u in uids:
        p = s.find(u)
        if p is None:
            continue
        it = catalog.item(p.item)
        if it["fixed"]:
            nf += 1
            key = f"f{nf}"
        else:
            no += 1
            key = f"o{no}"
        label = it["label"]
        if it["fixed"]:
            label += f", {100 * catalog.meta(p.item)['size'][2]:.0f} cm tall"
            try:
                from . import scenegen as SG
                wt = SG.worktop(s, p)
                if abs(wt - catalog.meta(p.item)["size"][2]) > 0.03:
                    label += f", its worktop at z {100 * wt:.0f}"
            except Exception:  # noqa: BLE001
                pass
        out[key] = {"uid": u, "kind": "furniture" if it["fixed"] else "object", "label": label,
                    "at": (float(p.pos[0]), float(p.pos[1])), "z": float(p.pos[2]), "yaw": float(p.yaw)}
    pts = [v["at"] for v in out.values()] or [(0.0, 0.0)]
    mid = ((min(p[0] for p in pts) + max(p[0] for p in pts)) / 2, (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2)
    return out, mid


def _lines(b, kind, ids, mid) -> str:
    rows = []
    for key, v in ids.items():
        if v["kind"] != kind:
            continue
        x, y = 100 * (v["at"][0] - mid[0]), 100 * (v["at"][1] - mid[1])
        extra = f", z {100 * v['z']:.0f}, facing {math.degrees(v.get('yaw', 0.0)) % 360:.0f} deg" if kind != "robot" else ""
        rows.append(f"- {key}: {v['label']} at x {x:.0f}, y {y:.0f}{extra}")
    return "\n".join(rows)


def parse_edits(text: str) -> list[dict]:
    f = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text or "", re.S)
    raw = f[-1] if f else None
    if raw is None:
        a = (text or "").rfind('{"edits"')
        if a < 0:
            return []
        raw = text[a:text.rfind("}") + 1]
    try:
        got = json.loads(raw).get("edits") or []
    except (ValueError, AttributeError):
        return []
    return [e for e in got if isinstance(e, dict) and e.get("do") in ("move", "turn", "remove", "add")][:MAX_EDITS]


def _num(v, d=0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else d
    except (TypeError, ValueError):
        return d


def _spot(s, item, x, y, yaw, z=None, uid=None) -> dict | None:
    """Where `item` lands with its middle over (x, y): the drop check (sim.support), on the
    highest surface there, or with `z` (cm) on the surface at about that height, with room above
    it for the item (a worktop under a shelf). None if it doesn't fit, or not level."""
    return _fit(s, item, x, y, yaw, z, uid)[0]


def _fit(s, item, x, y, yaw, z=None, uid=None) -> tuple:
    """_spot, and in plain words why it doesn't fit when it doesn't."""
    top = 3.0
    if z is not None:
        top = _num(z, -1) / 100 + 0.04
        if top <= 0.02:
            return None, "the surface height z wasn't a height above the floor"
    spot = s.support(item, x, y, yaw, top=top, exclude_uid=uid)
    if not spot["valid"]:
        return None, spot["reason"] or "something is in the way there"
    if not spot["level"]:
        return None, f"it would stand tilted there, half on {spot.get('surface', 'two things')}"
    if z is not None:
        if spot.get("surface") == "the floor" and _num(z, 0) > 5:
            return None, f"there is no surface at z {_num(z, 0):.0f} cm there, only the floor"
        h = float(catalog.meta(item)["size"][2])
        bottom = spot["pos"][2]
        excl = -1
        if uid:
            with s.lock:
                excl = s.m.body(f"obj_{uid}").id
        dist, _ = s._ray((x, y, bottom + 0.005), (0, 0, 1.0), excl)
        if dist is not None and dist < h:
            return None, (f"no room: it is {100 * h:.0f} cm tall and there are only "
                          f"{100 * dist:.0f} cm under what is above it")
    return spot, ""


def apply_edits(b, edits, ids, mid, addable: set, why: list | None = None) -> int:
    """The model's edits, each put down with the drop check (sim.support) or left out. Robots and
    furniture never move. Returns how many fit; `why` gets a line for each one left out."""
    s = b.sim
    done = 0
    why = [] if why is None else why

    def no(e, reason):
        line = f"{e.get('do')} {e.get('id') or e.get('item') or ''}: {reason}"
        why.append(line)
        print("look check: an edit didn't fit:", line)
    for e in edits:
        if b.stop:
            break
        try:
            if e["do"] == "add":
                item = str(e.get("item") or "")
                if item not in addable:
                    no(e, "only objects already in this scene can be added")
                    continue
                x, y = mid[0] + _num(e.get("x")) / 100, mid[1] + _num(e.get("y")) / 100
                yaw = math.radians(_num(e.get("deg")))
                spot, r = _fit(s, item, x, y, yaw, e.get("z"))
                if spot:
                    uid = s.add(item, spot["pos"], yaw)
                    b.objects.append(uid)
                    done += 1
                else:
                    no(e, r)
                continue
            v = ids.get(str(e.get("id") or ""))
            if v is not None and v["kind"] != "object":
                no(e, f"a {v['kind']} can't be moved or removed, only loose objects")
                continue
            if v is None or s.find(v["uid"]) is None:
                no(e, "no such id in the list")
                continue
            uid = v["uid"]
            if e["do"] == "remove":
                s.remove(uid)
                if uid in b.objects:
                    b.objects.remove(uid)
                done += 1
                continue
            p = s.find(uid)
            if e["do"] == "move":
                x, y = mid[0] + _num(e.get("x")) / 100, mid[1] + _num(e.get("y")) / 100
                yaw = p.yaw
            else:                                   # turn, where it stands
                cx, cy, _ = s.obj_at(uid)
                x, y, yaw = cx, cy, math.radians(_num(e.get("deg")))
            spot, r = _fit(s, p.item, x, y, yaw, e.get("z") if e["do"] == "move" else None, uid)
            if spot:
                s.move(uid, spot["pos"], yaw)
                done += 1
            else:
                no(e, r)
        except Exception as ex:  # noqa: BLE001     one edit that doesn't fit is left out
            no(e, f"error: {ex}")
    return done


def fake_look(text: str) -> str:
    """A pretend model's look (tests, WETLAB_SCENEGEN_FAKE): fine as it is. WETLAB_LOOK_FAKE_DELAY:
    seconds each look takes (to watch the page while a scene is polished)."""
    import os
    import time
    time.sleep(float(os.environ.get("WETLAB_LOOK_FAKE_DELAY", "0") or 0))
    return "SCORE: 9/10\nLooks like the real thing; nothing to change."
