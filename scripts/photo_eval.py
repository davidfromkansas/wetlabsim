"""Photo-to-scene eval: build the scene for a reference photo (playground/photoscene.py, every
object AI-made), then measure how close it is.

    python scripts/photo_eval.py --photo tests/photo_eval/lab.jpg --name lab --round 1
    python scripts/photo_eval.py --photo tests/photo_eval/kitchen.jpg --name kitchen --round 1 --model claude-opus-5-5

For each run, in <out>/<name>/round<N>/:
  photo.jpg              the reference photo
  render.jpg             the built scene from the photo's camera (as the model estimated it)
  opened.jpg             the same, with every door, drawer and lid opened
  side_by_side.jpg       photo | render | opened
  overview.jpg           the scene from above and a corner
  answer.txt             everything the building model wrote
  judge.txt              the judge model's answer
  report.json            objects, moving parts and their physics sweeps, scores

Scores: (a) the checklist of what the photo shows, each item present / partly / missing (judged
by a model from the photo and the renders, helped by the list of objects and joints); (b) moving
parts: every built object's doors, drawers and sashes swept open and shut in MuJoCo
(aimade.inspect); (c) a 0-10 look score for layout, sizes and colours, plus a crude numeric
colour-layout similarity (mean colour over a coarse grid, photo vs render).

The building and judging use the playground's own connections (photoscene.ask_stream): an
Anthropic or OpenAI key saved in Settings, or a ChatGPT sign-in.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import re
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "")
if not os.environ["MUJOCO_GL"]:
    del os.environ["MUJOCO_GL"]

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CHECKLISTS = {
    "lab": [
        "Island 1 (nearest): dark worktop on white base cabinets",
        "Island 1: several drawers that slide",
        "Island 1: cupboard doors that hinge",
        "Island 1: sink in the worktop",
        "Island 1: gooseneck tap",
        "Island 1: open knee-space bay",
        "Island 1: wood end panel",
        "Island 2 (middle): dark worktop, white drawers and doors, wood end panel",
        "Island 2: sink and gooseneck tap",
        "Island 2: open knee-space bay",
        "Island 3 (far right): dark worktop, white drawers and doors, wood end panel",
        "Island 3: sink and gooseneck tap",
        "Fume hood 1 with sliding glass sash",
        "Fume hood 2 with sliding glass sash",
        "Fume hood 3 with sliding glass sash",
        "Fume hood 4 with sliding glass sash",
        "Wood base cabinets under the fume hoods, with drawers and doors",
        "White base cabinets with dark top at the left wall",
        "Long window-side counter with white cabinets and drawers",
        "Tap on the window-side counter",
        "Windows (large glazed wall with mullions)",
        "Concrete column between the windows",
        "Walls (left wall, back wall with the fume hoods, window wall)",
    ],
    "kitchen": [
        "Tall oven tower (left)",
        "Microwave built into the tower, its door hinges open",
        "Wall oven in the tower, its door drops open (hinged at the bottom)",
        "Two drawers at the bottom of the tower that slide",
        "Doors at the top of the tower",
        "Glass-door upper cabinet left of the window",
        "Window with wooden frame and muntins",
        "Black sink in the worktop",
        "Black tap",
        "Base cabinet run under the window: drawers slide, doors hinge",
        "L-shaped base run on the right wall: drawers slide, doors hinge",
        "Corner glass-door upper cabinets (right of the window), doors hinge",
        "Induction hob (black glass) in the worktop",
        "White chimney range hood",
        "Two floating marble shelves",
        "Marble worktops",
        "Island with marble top",
        "Island with 9 drawers (3 x 3) that slide",
        "Green tiled walls (back and right)",
        "Wooden floor (the playground floor is fine)",
    ],
    "dining": [
        "Long wooden dining table on two slab legs",
        "6 wooden chairs along the far side",
        "6 wooden chairs along the near side",
        "12 place settings: a dinner plate with a smaller plate on it",
        "A fork left and a knife right of each setting",
        "A drinking glass at each setting",
        "Long wooden sideboard at the back, its 4 doors hinge open",
        "Pale rug under the table",
        "White walls with wood-framed tall windows / glass doors",
        "Track light rail over the table",
        "Wooden floor (the playground floor is fine)",
    ],
    "living": [
        "Wooden room door in its frame on the left wall, it hinges open",
        "Tall wooden display cabinet with glass doors that open",
        "2 woven baskets in the cabinet's open lower shelves",
        "Pale three-seat sofa with back cushions",
        "2 matching wooden-frame armchairs with pale cushions",
        "Wooden coffee table with 2 drawers that slide",
        "Low wooden TV unit with 2 doors that hinge and 2 drawers that slide",
        "Flat TV on the right wall",
        "Wooden storage chest whose lid lifts",
        "2 small round wooden side tables / stools",
        "White bin with a wooden lid",
        "Silver floor lamp",
        "Framed picture on the back wall",
        "Window / glass door with blind and sheer curtains",
        "Pale rug under the coffee table",
        "Wooden floor (the playground floor is fine)",
    ],
    "bedroom": [
        "Wooden room door in its frame on the left wall, it hinges open",
        "Tall wooden wardrobe: 2 doors that hinge open, 2 drawers below that slide",
        "Woven laundry basket with a lid",
        "Double bed with wooden frame and headboard, white duvet and 4 pillows",
        "2 bedside tables, each with 2 drawers that slide",
        "2 wall lamps above the bedside tables",
        "Wooden chest at the foot of the bed, its lid lifts",
        "Tall chest of drawers on the right wall, its drawers slide",
        "Wooden desk with a drawer that slides, and a wooden chair",
        "White bin with a wooden lid",
        "Framed picture above the bed",
        "Tall window with blind and sheer curtain",
        "Pale rug under the bed",
        "Wooden floor (the playground floor is fine)",
    ],
}

JUDGE = """You judge how faithfully a physics scene rebuilds a reference photo. The first picture is the \
REFERENCE PHOTO. Then come renders of the rebuilt MuJoCo scene: from the camera position the builder estimated \
for the photo, the same view with every door, drawer and lid opened, and overviews. Renders use flat colours and \
simple shapes; judge geometry, layout, proportions and colours, not texture or lighting. Scenes leave the ceiling out on \
purpose (it would block the view from above): ignore the ceiling.

The scene contains these objects (name: size w x d x h in m; moving parts):
{objects}

Checklist of what the photo shows:
{checklist}

For each checklist item decide: "yes" (present and recognisable, in roughly the right place), "partly" \
(present but clearly wrong: wrong place, size, missing its moving parts, wrong colour) or "no" (missing). \
Use the object list to confirm moving parts that are hard to see.

Then score 0-10 each: layout (where things are, relative to each other and to the camera), sizes \
(proportions and scale), colours (materials and colours), and overall (how close the render from the \
photo's camera is to the photo: 10 = could pass for the same room).

Answer with JSON only, exactly this shape:
{{"checklist": [{{"item": "...", "verdict": "yes|partly|no", "note": "short"}}],
 "layout": n, "sizes": n, "colours": n, "overall": n,
 "biggest_gaps": ["the most important things to fix, most important first, at most 8"]}}"""


def _jpg(data: bytes, px: int | None = None) -> Image.Image:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if px:
        im.thumbnail((px, px))
    return im


def _save(im: Image.Image, path: pathlib.Path):
    im.save(path, "JPEG", quality=88)


def grid_similarity(a: Image.Image, b: Image.Image, cols: int = 12, rows: int = 8) -> float:
    """Crude: 1 - mean colour distance over a coarse grid (0..1, 1 = same mean colours everywhere)."""
    a = np.asarray(a.resize((cols, rows), Image.BOX), dtype=float) / 255
    b = np.asarray(b.resize((cols, rows), Image.BOX), dtype=float) / 255
    return round(float(1 - np.linalg.norm(a - b, axis=2).mean() / math.sqrt(3)), 3)


def moving_parts(sim, uids) -> list[dict]:
    """Each placed object: its hinge and slide joints, and whether its physics sweep passes now."""
    from playground import aimade as AI
    from playground import catalog
    out = []
    m = sim.m
    for u in uids:
        p = sim.find(u)
        if p is None:
            continue
        pre = f"obj_{u}__"
        joints = []
        for j in range(m.njnt):
            if m.body(int(m.jnt_bodyid[j])).name.startswith(pre) and m.jnt_type[j] in (
                    int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                kind = "hinge" if m.jnt_type[j] == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide"
                lo, hi = m.jnt_range[j]
                rng = f"{math.degrees(lo):.0f}..{math.degrees(hi):.0f} deg" if kind == "hinge" else f"{lo:.2f}..{hi:.2f} m"
                joints.append({"name": m.joint(j).name.split("__", 1)[-1], "type": kind, "range": rng})
        sweep = "none"
        if joints and not AI.is_ai(p.item):
            sweep = "library"
        elif joints:
            try:
                AI.inspect(p.item)
                sweep = "pass"
            except AI.Bad as e:
                sweep = f"FAIL: {e}"
            except Exception as e:  # noqa: BLE001
                sweep = f"error: {e}"
        meta = catalog.meta(p.item)
        out.append({"uid": u, "name": catalog.item(p.item)["label"], "size": [round(v, 2) for v in meta["size"]],
                    "mass": round(meta.get("mass") or 0, 1), "joints": joints, "sweep": sweep})
    return out


def judge(photo: bytes, pics: list[tuple[str, bytes]], objects: list[dict], checklist: list[str], model: str) -> tuple[dict, str]:
    from playground import lookcheck as LC
    from playground import photoscene as PS
    lines = []
    for o in objects:
        mv = ", ".join(f"{j['name']} ({j['type']})" for j in o["joints"]) or "none"
        lines.append(f"- {o['name']}: {' x '.join(str(v) for v in o['size'])}; {mv}; sweep {o['sweep'].split(':')[0]}")
    text = JUDGE.format(objects="\n".join(lines) or "(none)", checklist="\n".join(f"- {c}" for c in checklist))
    import base64
    content = [{"type": "text", "text": "REFERENCE PHOTO:"},
               {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": base64.b64encode(photo).decode()}},
               {"type": "text", "text": text}] + LC.images(pics)
    ans = PS.ask_stream(model, content, False, "medium", lambda t: None, lambda t: None, lambda: False,
                        system="You are a strict, careful evaluator of 3D scene reconstructions.")
    m = re.search(r"\{.*\}", ans, re.S)
    try:
        return json.loads(m.group(0)) if m else {}, ans
    except ValueError:
        return {}, ans


def use_codex_login(path: str):
    """The OpenAI connection for this run: the Codex login at `path`, read at each call and kept
    there when Codex refreshes it (a copy would split one refresh token between two places)."""
    from playground import scenegen as SG
    real = SG._cred

    def cred(provider, public):
        if provider == "openai":
            return "chatgpt", pathlib.Path(path).read_text()
        return real(provider, public)
    SG._cred = cred

    def keep(provider, login):
        if provider == "openai":
            tmp = pathlib.Path(path).with_suffix(".tmp")
            tmp.write_text(login)
            os.chmod(tmp, 0o600)
            tmp.replace(path)
    SG.ACCT.update_login = keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", help="a reference photo (photo-to-scene)")
    ap.add_argument("--prompt", help="or a request in words (prompt-to-scene)")
    ap.add_argument("--name", required=True, help="lab or kitchen (picks the checklist), or a name for a prompt")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--model", default="claude-fable-5-2")
    ap.add_argument("--judge-model", default="claude-opus-5-5")
    ap.add_argument("--out", default=os.path.expanduser("~/wetlabsim-runs/photo-dec8"))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--where", choices=["local", "modal"], default="local",
                    help="where Codex runs for a ChatGPT sign-in (modal = in Modal Sandboxes, as on the site)")
    ap.add_argument("--codex-login", help="use this Codex login file (e.g. ~/.codex/auth.json) as the ChatGPT "
                    "sign-in, live: a refreshed login is written back to it, so the two never split")
    a = ap.parse_args()
    if a.codex_login:
        use_codex_login(os.path.expanduser(a.codex_login))
    if a.where == "modal":              # Codex runs in Modal Sandboxes, as on the site
        from playground import scenegen as SG
        SG.WHERE = "modal"
    if a.prompt:
        return prompt_eval(a)

    from playground import photoscene as PS
    from playground import lookcheck as LC
    from playground.sim import PlaygroundSim

    out = pathlib.Path(a.out) / a.name / f"round{a.round}"
    out.mkdir(parents=True, exist_ok=True)
    raw = pathlib.Path(a.photo).read_bytes()
    photo, _ = PS.jpeg_from_data_url("data:image/jpeg;base64," + __import__("base64").b64encode(raw).decode())
    ref = _jpg(photo)
    aspect = ref.width / ref.height
    _save(ref, out / "photo.jpg")

    class Sess:
        unsent: dict = {}
    sim = PlaygroundSim(placed=[], stations=[])
    rec = PS.keep_photo(f"eval{a.round}", photo, out)
    b = PS.PhotoBuild(sim, Sess(), photo, "", a.model, False, rec)
    t0 = time.time()
    import threading

    def progress():
        while b.active() or getattr(b, "polishing", False) or time.time() - t0 < 5:
            st = b.status()
            print(f"{(time.time() - t0) / 60:5.1f} min  {st['phase']:8s} {st['counts']}  {st['now'][:50]}", flush=True)
            time.sleep(60)
    threading.Thread(target=progress, daemon=True).start()
    b._run()
    took = time.time() - t0
    st = b.status()
    (out / "answer.txt").write_text("\n\n".join(b.answers))
    (out / "thinking.txt").write_text(b.thinking)
    print(f"build: {st['phase']} in {took / 60:.1f} min, {st['counts']}, skipped {st['skipped']}, error {st['error']!r}")

    uids = list(b.objects)
    render = LC.photo_view(sim, b.camera, b.offset, 1024, aspect)
    opened = LC.photo_view(sim, b.camera, b.offset, 1024, aspect, opened_uids=uids)
    (out / "render.jpg").write_bytes(render)
    (out / "opened.jpg").write_bytes(opened)
    focus = []
    for u in uids:
        p = sim.find(u)
        if p is not None:
            focus.append(tuple(p.pos[:2]))
    over = LC.scene_views(sim, focus, []) if focus else []
    if over:
        ims = [_jpg(j) for _, j in over]
        canvas = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)), "white")
        x = 0
        for i in ims:
            canvas.paste(i, (x, 0))
            x += i.width
        _save(canvas, out / "overview.jpg")
    w = 900
    parts = [ref.resize((w, int(w / aspect))), _jpg(render).resize((w, int(w / aspect))),
             _jpg(opened).resize((w, int(w / aspect)))]
    sbs = Image.new("RGB", (w * 3, parts[0].height), "white")
    for k, im in enumerate(parts):
        sbs.paste(im, (k * w, 0))
    _save(sbs, out / "side_by_side.jpg")

    objects = moving_parts(sim, uids)
    report = {"photo": a.photo, "model": a.model, "minutes": round(took / 60, 1),
              "usable_minutes": round((st.get("usable_s") or took) / 60, 1),
              "photo_scores": st.get("photo_scores"), "rounds_landed": st.get("landed"), "phase": st["phase"],
              "error": st["error"], "counts": st["counts"], "skipped": st["skipped"], "camera": b.camera,
              "looks": getattr(b, "looks", []), "objects": objects,
              "moving_objects": sum(1 for o in objects if o["joints"]),
              "joints": sum(len(o["joints"]) for o in objects),
              "sweeps_failed": [o["name"] for o in objects if o["sweep"].startswith(("FAIL", "error"))],
              "grid_similarity": grid_similarity(ref, _jpg(render))}
    if not a.no_judge and uids:
        pics = [("from the photo's camera", render), ("from the photo's camera, everything opened", opened)] + over
        try:
            verdict, ans = judge(photo, pics, objects, CHECKLISTS.get(a.name, []), a.judge_model)
        except Exception as e:  # noqa: BLE001     no judge: the rest of the report still stands
            verdict, ans = {}, f"judge failed: {e}"
        (out / "judge.txt").write_text(ans)
        report["judge"] = verdict
        cl = verdict.get("checklist") or []
        report["checklist_score"] = round(sum({"yes": 1, "partly": 0.5}.get(c.get("verdict"), 0) for c in cl)
                                          / max(1, len(cl)), 2)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    j = report.get("judge", {})
    print(json.dumps({k: report.get(k) for k in ("minutes", "usable_minutes", "photo_scores", "counts", "skipped", "moving_objects", "joints",
                                                "sweeps_failed", "grid_similarity", "checklist_score")}, indent=1))
    print("judge:", {k: j.get(k) for k in ("layout", "sizes", "colours", "overall")})
    print("gaps:", *j.get("biggest_gaps", []), sep="\n - ")
    print("out:", out)


JUDGE_PROMPT = """You judge a robot-playground scene built from a request in words. The pictures are renders \
of the scene in MuJoCo (simple shapes, flat colours). The request was:

{prompt}

The scene contains (name: size w x d x h in m; moving parts):
{objects}

Score 0-10 each: fit (does it look like the place asked for, with what the request names), layout (sensible \
places, on sensible surfaces, facing the right way, robots able to reach their task), physics (nothing \
floating, sunk, overlapping or fallen), overall. Answer with JSON only:
{{"fit": n, "layout": n, "physics": n, "overall": n, "missing": ["..."], "biggest_gaps": ["at most 6"]}}"""


def prompt_eval(a):
    """The same eval for Describe a scene: build from words, draw it, judge it against the words."""
    from playground import lookcheck as LC
    from playground import photoscene as PS
    from playground import scenegen as SG
    from playground.sim import PlaygroundSim
    out = pathlib.Path(a.out) / a.name / f"round{a.round}"
    out.mkdir(parents=True, exist_ok=True)

    class Sess:
        unsent: dict = {}
    sim = PlaygroundSim(placed=[], stations=[])
    b = SG.Build(sim, Sess(), a.prompt, None, a.model, False)
    t0 = time.time()
    b._run()
    took = time.time() - t0
    st = b.status()
    (out / "answer.txt").write_text("\n\n".join(b.answers))
    print(f"build: {st['phase']} in {took / 60:.1f} min, skipped {st['skipped']}, error {st['error']!r}")
    stations = [sim.station(u) for u in b.stations if sim.station(u) is not None]
    focus = [tuple(sim.find(u).pos[:2]) for u in b.objects if sim.find(u) is not None] + \
        [tuple(x.pos[:2]) for x in stations]
    pics = LC.scene_views(sim, focus, stations) if focus else []
    if pics:
        ims = [_jpg(j) for _, j in pics]
        canvas = Image.new("RGB", (sum(i.width for i in ims), max(i.height for i in ims)), "white")
        x = 0
        for i in ims:
            canvas.paste(i, (x, 0))
            x += i.width
        _save(canvas, out / "overview.jpg")
    objects = moving_parts(sim, list(b.objects))
    report = {"prompt": a.prompt, "model": a.model, "minutes": round(took / 60, 1), "phase": st["phase"],
              "error": st["error"], "skipped": st["skipped"], "robots": len(b.stations), "objects": objects,
              "made": sum(1 for o in objects if o["sweep"] not in ("library",) and o["uid"]),
              "sweeps_failed": [o["name"] for o in objects if o["sweep"].startswith(("FAIL", "error"))],
              "looks": getattr(b, "looks", [])}
    if not a.no_judge and pics:
        lines = [f"- {o['name']}: {' x '.join(str(v) for v in o['size'])}; "
                 f"{', '.join(j['name'] for j in o['joints']) or 'none'}" for o in objects]
        ans = PS.ask_stream(a.judge_model, [{"type": "text", "text": JUDGE_PROMPT.format(
            prompt=a.prompt, objects="\n".join(lines))}] + LC.images(pics), False, "medium",
            lambda t: None, lambda t: None, lambda: False, system="You are a strict, careful evaluator of 3D scenes.")
        (out / "judge.txt").write_text(ans)
        m = re.search(r"\{.*\}", ans, re.S)
        try:
            report["judge"] = json.loads(m.group(0)) if m else {}
        except ValueError:
            report["judge"] = {}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report.get(k) for k in ("minutes", "phase", "robots", "skipped", "sweeps_failed")}, indent=1))
    print("judge:", report.get("judge"))
    print("out:", out)


if __name__ == "__main__":
    main()
