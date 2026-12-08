"""A scene from a photo (playground/photoscene.py) and AI-made objects (playground/aimade.py):
the model's MJCF is cleaned, measured and shaken before it goes into a scene; a failing object
goes back to the model; the scene is put down in a session and saved with it. No model is asked
(WETLAB_SCENEGEN_FAKE)."""
import base64
import io
import json
import math
import time
import re

import mujoco
import pytest
from PIL import Image

from playground import aimade as AI
from playground import catalog
from playground import photoscene as PS
from playground import world as W

MUG = """<mujoco><worldbody><body name="mug">
<geom type="cylinder" size="0.04 0.005" pos="0 0 -0.045" rgba="0.2 0.4 0.8 1" mass="0.08"/>
<geom type="box" size="0.04 0.004 0.05" pos="0 0.038 0" mass="0.05"/>
<geom type="box" size="0.04 0.004 0.05" pos="0 -0.038 0" mass="0.05"/>
</body></worldbody></mujoco>"""


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    monkeypatch.setenv("WETLAB_SCENEGEN_FAKE", "1")
    monkeypatch.setenv("WETLAB_PHOTOSCENE_FAKE_DELAY", "0")


def test_clean_keeps_plain_shapes_and_drops_the_rest():
    xml = AI.clean("""<mujoco><asset><texture name="t" file="/etc/passwd"/><material name="m" rgba="1 0 0 1"/></asset>
<worldbody><light pos="0 0 1"/><camera name="c"/><body name="b"><freejoint/><geom type="box" size=".1 .1 .1" material="m" mass="1"/>
<body name="lid" pos="0 0 .1"><joint type="hinge" axis="1 0 0" range="0 90"/><geom type="box" size=".1 .1 .01" mass=".1"/></body>
</body></worldbody><actuator><motor joint="x"/></actuator></mujoco>""")
    assert "texture" not in xml and "light" not in xml and "camera" not in xml and "freejoint" not in xml
    assert "actuator" not in xml and 'name="j0"' in xml          # unnamed joints get names
    for bad in ('<mujoco><worldbody><geom type="mesh" mesh="x"/></worldbody></mujoco>',
                '<mujoco><include file="x.xml"/><worldbody/></mujoco>',
                '<mujoco><worldbody><body><joint type="ball"/><geom type="sphere" size=".1"/></body></worldbody></mujoco>',
                '<!DOCTYPE x [<!ENTITY a "b">]><mujoco/>', "not xml"):
        with pytest.raises(AI.Bad):
            AI.clean(bad)


def test_measure_gives_size_bottom_centre_and_mass():
    size, frame, mass = AI.measure(AI.clean(MUG))
    assert size == pytest.approx([0.08, 0.084, 0.1], abs=1e-3)
    assert frame[2] == pytest.approx(0.05, abs=1e-3)       # the model's origin sits 5 cm above its bottom
    assert mass == pytest.approx(0.18)


def test_shake_catches_an_object_that_sinks_or_explodes():
    ok = AI.clean(MUG)
    uid = AI.register("Mug", ok, False, *AI.measure(ok))
    AI.shake(uid)
    roll = AI.clean('<mujoco><worldbody><body euler="90 0 0"><geom type="cylinder" size=".05 .2" mass="1"/></body></worldbody></mujoco>')
    uid2 = AI.register("Roller", roll, False, *AI.measure(roll))
    AI.shake(uid2)              # lying on its side it rests (rolls only if pushed)
    ghost = AI.clean('<mujoco><worldbody><body><geom type="box" size=".1 .1 .1" mass="1" contype="0" conaffinity="0"/>'
                     '</body></worldbody></mujoco>')
    uid3 = AI.register("Ghost", ghost, False, *AI.measure(ghost))
    with pytest.raises(AI.Bad, match="sinks"):
        AI.shake(uid3)          # no collision shapes: it falls through the floor


def _reg(name, body, fixed=False):
    xml = AI.clean(f"<mujoco><worldbody>{body}</worldbody></mujoco>")
    return AI.register(name, xml, fixed, *AI.measure(xml))


CUP_WALLS = "".join(
    f'<geom type="box" size="0.012 0.003 0.045" pos="{0.03 * math.cos(a):.4f} {0.03 * math.sin(a):.4f} 0.055" '
    f'euler="0 0 {math.degrees(a) + 90:.2f}" mass="0.02"/>' for a in [k * math.pi / 6 for k in range(12)])


def test_inspect_passes_a_well_made_cup_and_cabinet():
    AI.inspect(_reg("Coffee cup", f'<body><geom type="cylinder" size="0.03 0.005" pos="0 0 0.005" mass="0.05"/>{CUP_WALLS}</body>'))
    AI.inspect(_reg("Mug", MUG.split("<worldbody>")[1].split("</worldbody>")[0]))
    cabinet = ('<body><geom type="box" size="0.3 0.3 0.01" pos="0 0 0.01" mass="5"/>'
               '<geom type="box" size="0.3 0.01 0.3" pos="0 0.29 0.3" mass="5"/>'
               '<body name="door" pos="-0.3 -0.32 0.3"><joint name="door_hinge" type="hinge" axis="0 0 1" '
               'range="-110 0" damping="0.2" armature="0.01"/>'
               '<geom type="box" size="0.3 0.01 0.28" pos="0.3 0 0" mass="2"/></body></body>')
    AI.inspect(_reg("Cabinet", cabinet, fixed=True))


def test_inspect_catches_a_solid_or_bottomless_container():
    with pytest.raises(AI.Bad, match="hollow"):
        AI.inspect(_reg("Glass beaker", '<body><geom type="cylinder" size="0.03 0.05" pos="0 0 0.05" mass="0.2"/></body>'))
    with pytest.raises(AI.Bad, match="no bottom"):
        AI.inspect(_reg("Plastic cup", f"<body>{CUP_WALLS}</body>"))


def test_inspect_catches_a_door_that_cannot_open():
    blocked = ('<body><geom type="box" size="0.3 0.3 0.01" pos="0 0 0.01" mass="5"/>'
               '<geom name="post" type="box" size="0.02 0.05 0.3" pos="-0.2 -0.4 0.3" mass="1"/>'
               '<body name="door" pos="-0.3 -0.32 0.3"><joint name="door_hinge" type="hinge" axis="0 0 1" '
               'range="-110 0" damping="0.2" armature="0.01"/>'
               '<geom type="box" size="0.3 0.01 0.28" pos="0.3 0 0" mass="2"/></body></body>')
    with pytest.raises(AI.Bad, match="door_hinge.*only opens"):
        AI.inspect(_reg("Blocked cabinet", blocked, fixed=True))


def test_thin_light_things_stay_on_a_table():
    # Every shape is at least 3 mm thick and AI-made contacts are as stiff as the library's (solref
    # 0.005 s): a sheet of paper, a fork and a plate dropped 40 cm stay on the tabletop.
    paper = _reg("Paper sheet", '<body><geom type="box" size="0.1 0.15 0.0003" pos="0 0 0.0003" mass="0.005"/></body>')
    assert 'size="0.1 0.15 0.0015"' in AI.get(paper)["xml"]
    AI.inspect(paper)
    fork = ('<body><geom type="box" size="0.012 0.06 0.001" pos="0 0.05 0.001" mass="0.02"/>'
            '<geom type="capsule" fromto="0 -0.1 0.002 0 0 0.002" size="0.004" mass="0.03"/></body>')
    AI.inspect(_reg("Fork", fork))
    plate = '<body><geom type="cylinder" size="0.13 0.004" pos="0 0 0.004" mass="0.5"/></body>'
    AI.inspect(_reg("Dinner plate", plate))


def test_inspect_catches_something_that_passes_through_a_table():
    soft = '<body><geom type="box" size="0.1 0.15 0.0003" pos="0 0 0.0003" mass="0.005" solref="0.2 1"/></body>'
    with pytest.raises(AI.Bad, match="passes through"):
        AI.inspect(_reg("Paper sheet", soft))


def test_ai_items_work_like_library_items():
    xml = AI.clean(MUG)
    uid = AI.register("Mug", xml, False, *AI.measure(xml))
    assert catalog.item(uid)["label"] == "Mug" and catalog.item(uid)["tab"] == "AI-made"
    m = W.build([W.Placed("o_1", uid, (0.5, 0.0, 0.0), 0.3)], [])
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj_o_1") >= 0
    # saved with a session and registered again from it
    saved = json.loads(json.dumps(AI.export([uid])))
    AI._REG.pop(uid)
    assert AI.load(saved) == [uid] and catalog.meta(uid)["size"] == saved[uid]["size"]


def test_parse_scene():
    title, objs = PS.parse_scene(PS.FAKE_SCENE)
    assert title == "Small kitchen" and [o["name"] for o in objs] == ["Counter", "Microwave", "Mug"]
    assert objs[1]["z"] == pytest.approx(0.9) and objs[2]["kind"] == "loose" and "<mujoco>" in objs[0]["xml"]


def _photo() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "white").save(buf, "PNG")
    data, _ = PS.jpeg_from_data_url("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    return data


class _Sess:
    def __init__(self):
        self.unsent = {}


def _build(tmp_path, sim, cousin=False):
    rec = PS.keep_photo("feedbeef", _photo(), tmp_path)
    assert (tmp_path / rec["file"]).exists()
    return PS.PhotoBuild(sim, _Sess(), _photo(), "", "claude-fable-5-2", False, rec, cousin=cousin)


def test_photo_build_puts_a_settled_scene_down(tmp_path):
    from playground.sim import PlaygroundSim
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    b._run()
    st = b.status()
    assert st["phase"] == "done" and st["counts"]["placed"] == 3 and not st["skipped"], st
    assert "Setting the scale" in st["thinking"] and st["title"] == "Small kitchen"
    for _ in range(int(2.0 / s.m.opt.timestep)):
        mujoco.mj_step(s.m, s.d)
    mug = next(p for p in s.placed if catalog.item(p.item)["label"] == "Mug")
    z = s.d.xpos[s.m.body(f"obj_{mug.uid}").id][2]
    assert 0.85 < z < 0.95                     # still standing on the counter
    b.undo()
    assert not s.placed


def test_a_failing_object_goes_back_to_the_model(tmp_path, monkeypatch):
    from playground.sim import PlaygroundSim
    monkeypatch.setattr(PS, "SPLIT", False)               # one answer for the whole scene
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    bad = '<scene title="Desk" objects="1"><object name="Mug" kind="loose" x="0" y="0" z="0" yaw="0"><mujoco><worldbody><body><geom type="mesh"/></body></worldbody></mujoco></object></scene>'
    good = f'<object name="Mug" kind="loose" x="0" y="0" z="0" yaw="0">{MUG}</object>'
    asked = []

    def ask(text, effort):
        asked.append(text)
        return bad if len(asked) == 1 else good
    monkeypatch.setattr(b, "_ask", ask)
    b._run()
    assert b.phase == "done" and b.counts["retries"] == 1 and len(asked) == 2
    assert "geom type 'mesh' isn't allowed" in asked[1]


def test_an_object_that_never_passes_is_left_out(tmp_path, monkeypatch):
    from playground.sim import PlaygroundSim
    monkeypatch.setattr(PS, "SPLIT", False)               # one answer for the whole scene
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    title, objs = PS.parse_scene(PS.FAKE_SCENE)
    broken = PS.FAKE_SCENE.replace('<geom type="cylinder" size="0.04 0.005"', '<geom type="mesh" size="0.04 0.005"')
    monkeypatch.setattr(b, "_ask", lambda text, effort: broken if "Rebuild" in text else "no fix")
    b._run()
    assert b.phase == "done" and b.skipped == ["Mug"] and b.counts["placed"] == 2


def test_an_inspection_problem_is_fixed_until_the_last_try_then_the_object_is_kept(tmp_path, monkeypatch):
    from playground.sim import PlaygroundSim
    monkeypatch.setattr(PS, "SPLIT", False)               # one answer for the whole scene
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    solid = ('<scene title="Lab" objects="1"><object name="Glass beaker" kind="loose" x="0" y="0" z="0" yaw="0">'
             '<mujoco><worldbody><body><geom type="cylinder" size="0.03 0.05" pos="0 0 0.05" mass="0.2"/>'
             '</body></worldbody></mujoco></object></scene>')
    asked = []

    def ask(text, effort):
        asked.append(text)
        return solid               # the "fix" is still solid
    monkeypatch.setattr(b, "_ask", ask)
    b._run()
    assert b.phase == "done" and b.counts["placed"] == 1 and not b.skipped
    tries = PS.MAX_TRIES
    assert b.counts["retries"] == tries - 1 and len(asked) == tries and "hollow" in asked[1]
    assert "Kept the glass beaker" in b.thinking


def test_object_card_lists_moving_parts_and_friction():
    xml = AI.clean('<mujoco><worldbody><body name="cab"><geom type="box" size=".3 .2 .4" friction="0.6" mass="20"/>'
                   '<body name="door_1" pos="-.3 -.2 0"><joint type="hinge" axis="0 0 1" range="0 90"/>'
                   '<geom type="box" size=".15 .01 .4" mass="2"/></body>'
                   '<body name="door_2" pos=".3 -.2 0"><joint type="hinge" axis="0 0 1" range="-90 0"/>'
                   '<geom type="box" size=".15 .01 .4" mass="2"/></body>'
                   '<body pos="0 -.2 .3"><joint type="slide" axis="0 -1 0" range="0 .3"/>'
                   '<geom type="box" size=".2 .01 .05" mass="1"/></body></body></worldbody></mujoco>')
    uid = AI.register("Cabinet", xml, True, *AI.measure(xml))
    m = catalog.meta(uid)
    assert m["parts"] == "2 doors and 1 sliding part" and m["friction"] == 0.6


def test_a_wall_is_allowed(tmp_path):
    wall = AI.clean('<mujoco><worldbody><body name="wall"><geom type="box" size="5 0.06 1.5" mass="750" '
                    'rgba="0.9 0.8 0.3 1"/></body></worldbody></mujoco>')
    uid = AI.register("Wall (back)", wall, True, *AI.measure(wall))
    AI.shake(uid)
    assert catalog.meta(uid)["size"][0] == pytest.approx(10.0)


def test_the_answer_is_kept_with_the_photo(tmp_path):
    from playground.sim import PlaygroundSim
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    b._run()
    rec = b.photo_rec
    assert rec.get("answer") and "<scene" in (tmp_path / rec["answer"]).read_text()


def test_thinking_steps_without_words_are_counted(tmp_path):
    from playground.sim import PlaygroundSim
    b = _build(tmp_path, PlaygroundSim(placed=[], stations=[]))
    b._think(PS.STEP)
    b._think(PS.STEP)
    st = b.status()
    assert st["steps"] == 2 and st["thinking"] == "" and st["quiet"] < 5


def test_time_limit_stops_a_silent_model(monkeypatch):
    import subprocess
    import time as T
    monkeypatch.setattr(PS, "PHOTO_TIMEOUT", 1)
    p = subprocess.Popen(["sleep", "30"], stdout=subprocess.PIPE, text=True)   # prints nothing, like Codex writing
    t0 = T.time()
    w = PS._watch(p.kill, lambda: False)
    for _ in p.stdout:
        pass
    p.wait()
    w.done()
    assert w.over.is_set() and T.time() - t0 < 5


def test_codex_session_log_reasoning_counts_as_steps(tmp_path):
    import time as T
    got = []
    log = tmp_path / "sessions" / "2026" / "r.jsonl"
    log.parent.mkdir(parents=True)
    done = PS._follow_logs(str(tmp_path / "sessions"), lambda line: got.append(line))
    log.write_text('{"type":"event_msg","payload":{"type":"item_completed","item":{"id":"r1","type":"Reasoning","summary_text":[]}}}\n')
    T.sleep(1.5)
    done.set()
    T.sleep(1.2)
    assert len(got) == 1


def test_codex_reasoning_lines_become_steps(monkeypatch):
    lines = ['{"type":"event_msg","payload":{"type":"item_completed","item":{"id":"r1","type":"Reasoning","summary_text":[]}}}',
             '{"type":"item.completed","item":{"id":"r1","type":"reasoning","text":""}}',          # same item again
             '{"type":"item.completed","item":{"id":"r2","type":"reasoning","text":"Measuring the bench"}}',
             '{"type":"item.started","item":{"id":"r3","type":"reasoning"}}']

    def fake_local(model, prompt, imgs, login, effort, event, stopped):
        for ln in lines:
            event(ln)
        return "<scene/>", login
    monkeypatch.setattr(PS, "_codex_local_stream", fake_local)
    monkeypatch.setattr(PS.SG, "WHERE", "local")
    got = []
    PS._codex_stream("m", "sys", [{"type": "text", "text": "x"}], "{}", "high", got.append, lambda t: None, lambda: False)
    assert got == [PS.STEP, "\n\nMeasuring the bench"]


def test_a_thought_in_both_stdout_and_the_session_log_shows_once(monkeypatch):
    out = '{"type":"item.completed","item":{"id":"item_0","type":"reasoning","text":"**Mapping the bench**\\n**Hollow flask**"}}'
    log = '{"type":"event_msg","payload":{"type":"item_completed","item":{"id":"rs_1","type":"Reasoning","summary_text":["**Mapping the bench**","**Hollow flask**"]}}}'

    def fake_local(model, prompt, imgs, login, effort, event, stopped):
        event(log, True)                 # the log can come first...
        event(out)
        event(log.replace("rs_1", "rs_2").replace("Hollow", "Thin"), True)   # ...after stdout it is ignored
        return "<scene/>", login
    monkeypatch.setattr(PS, "_codex_local_stream", fake_local)
    monkeypatch.setattr(PS.SG, "WHERE", "local")
    got = []
    PS._codex_stream("m", "sys", [{"type": "text", "text": "x"}], "{}", "high", got.append, lambda t: None, lambda: False)
    assert got == ["\n\n**Mapping the bench** **Hollow flask**"]


def test_split_mode_plans_then_builds_in_parallel(tmp_path, monkeypatch):
    from playground.sim import PlaygroundSim
    monkeypatch.setattr(PS, "SPLIT", True)
    monkeypatch.setattr(PS, "PER_BUILDER", 1)          # 3 objects -> 3 builders at once
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    asked = []
    real = b._ask
    monkeypatch.setattr(b, "_ask", lambda text, effort, on_text=None, images=(), system=None:
                        (asked.append(text[:20]), real(text, effort, on_text, images, system))[1])
    b._run()
    st = b.status()
    assert st["phase"] == "done" and st["counts"]["placed"] == 3 and not st["skipped"], st
    assert asked[0].startswith("Plan a sim-ready") and sum(a.startswith("Here is the plan") for a in asked) == 3


def test_split_items_mixes_big_and_small():
    items = [{"name": str(k), "w": str(k), "d": "1", "h": "1"} for k in range(1, 21)]
    groups = PS.split_items(items)
    assert len(groups) == 7 and sum(len(g) for g in groups) == 20        # PER_BUILDER 3 each
    assert {g[0]["name"] for g in groups} == {"20", "19", "18", "17", "16", "15", "14"}


# ------------------------------------------------------------------ digital cousin (kept, off by default)
def _counter_row():
    """A stand-in library object (the library's files aren't on every test machine): the fake
    scene's counter, registered as an AI-made item, listed as the library's one piece of furniture."""
    o = next(x for x in PS.parse_scene(PS.FAKE_SCENE)[1] if x["name"] == "Counter")
    xml = AI.clean(o["xml"])
    size, frame, mass = AI.measure(xml)
    uid = AI.register("Kitchen counter", xml, True, size, frame, mass)
    return {"id": uid, "tab": "Furniture", "label": "Kitchen counter", "fixed": True, "size": size,
            "soft": False, "cat": ["Kitchen", "Counters"]}


def test_ai_makes_everything_by_default():
    from playground.sim import PlaygroundSim
    rec = {"id": "c0ffee00"}
    b = PS.PhotoBuild(PlaygroundSim(placed=[], stations=[]), _Sess(), _photo(), "", "claude-fable-5-2", False, rec)
    assert not b.cousin and not b.status()["cousin"]


def test_cousin_uses_the_library_and_makes_only_what_it_lacks(tmp_path, monkeypatch):
    from playground.sim import PlaygroundSim
    row = _counter_row()
    monkeypatch.setattr(PS, "_library_rows", lambda: [row])
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s, cousin=True)
    b._run()
    st = b.status()
    assert st["phase"] == "done", st
    assert st["counts"]["library"] == 1 and st["counts"]["made"] == 2 and not st["skipped"], st
    assert st["counts"]["placed"] == 4                     # the wall, the counter, the microwave, the mug
    asks = [a for a in b.answers if a.startswith("===== asked: Make this object")]
    assert len(asks) == 2                                  # only the two the library lacks were made
    assert any(p.item == row["id"] for p in s.placed)      # the library's counter is in the scene
    labels = {catalog.item(p.item)["label"] for p in s.placed}
    assert {"Wall (back)", "Microwave", "Mug"} <= labels
    states = {r["name"]: r["state"] for r in st["rows"]}
    assert states["Counter"] == "ok" and states["Wall (back)"] == "ok"
    for _ in range(int(2.0 / s.m.opt.timestep)):
        mujoco.mj_step(s.m, s.d)
    mug = next(p for p in s.placed if catalog.item(p.item)["label"] == "Mug")
    assert s.d.xpos[s.m.body(f"obj_{mug.uid}").id][2] > 0.5    # on the counter, not on the floor
    b.undo()
    assert not s.placed


def test_cousin_with_no_match_makes_it(tmp_path, monkeypatch):
    from playground.sim import PlaygroundSim
    monkeypatch.setattr(PS, "_library_rows", lambda: [])
    b = _build(tmp_path, PlaygroundSim(placed=[], stations=[]), cousin=True)
    b._run()
    st = b.status()
    assert st["phase"] == "done", st
    assert st["counts"]["library"] == 0 and st["counts"]["made"] == 3


def test_clean_cousin_keeps_to_the_library_and_turns_plus_y_fronts(monkeypatch):
    rows = [{"id": "countertop", "label": "Countertop", "fixed": True, "size": [1.0, 0.6, 0.9]},
            {"id": "mug", "label": "Mug", "fixed": False, "size": [0.1, 0.1, 0.1]}]
    title, walls, objs = PS.clean_cousin({"title": "K", "walls": [{"name": "Wall", "w": 3, "h": 2.5, "x": 1},
                                                                   {"name": "tiny", "w": 0.01, "h": 2}],
                                          "objects": [{"name": "Counter", "match": "countertop", "yaw": 0},
                                                      {"name": "Mug", "match": "unicorn"},
                                                      {"name": "Mug", "match": "make"},
                                                      {"name": "Kettle", "match": "make", "size": [0.2, 0.2, 0.25]}]},
                                         rows)
    assert title == "K" and len(walls) == 1 and walls[0]["d"] == 0.12
    assert [o["name"] for o in objs] == ["Counter", "Mug", "Mug 2", "Kettle"]
    assert objs[0]["item"] == "countertop" and abs(objs[0]["yaw"] - math.pi) < 1e-9    # front faces +y
    assert objs[1]["item"] == "mug" and not objs[1]["fixed"]      # an unknown id, but its name is a library label
    assert objs[3]["item"] is None and objs[3]["want"] == [0.2, 0.2, 0.25]


def test_cousin_prompt_lists_the_library():
    rows = [{"id": "mug", "label": "Mug", "fixed": False, "size": [0.1, 0.08, 0.1], "cat": ["Kitchen", "Cups"]}]
    t = PS.library_text(rows)
    assert t == "- mug: Mug | Kitchen > Cups | 10x8x10 cm | object"
    assert "{" not in PS.COUSIN_SYSTEM.format(library=t, max_made=15).split("Answer with JSON")[0]


def test_the_camera_estimate_is_read_from_the_scene_tag():
    cam = PS.parse_camera('<scene title="Lab" objects="3" camera_height="1.4" camera_pitch="-20" camera_fov="95">')
    assert cam == {"height": 1.4, "pitch": -20.0, "fov": 95.0}
    assert PS.parse_camera('<scene title="Lab" camera_height="40" camera_fov="x">') == PS.CAMERA


def test_the_scene_is_compared_with_the_photo_from_its_camera(tmp_path, monkeypatch):
    """Level 3: the model sees the scene from the photo's camera and moves furniture, fixes the
    camera and adds what is missing; a worse round is undone."""
    from playground import lookcheck as LC
    from playground.sim import PlaygroundSim
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    answers = iter([
        'SCORE: 5/10\nThe counter is too far left; the stool is missing.\n```json\n{"edits": ['
        '{"do": "move", "id": "o1", "x": 0.3, "y": 1.6}, {"do": "camera", "height": 1.5, "pitch": -15, "fov": 80}]}\n```\n'
        f'<scene title="additions" objects="1"><object name="Stool" kind="loose" x="-0.9" y="1.2" z="0" yaw="0">{MUG}</object></scene>',
        "SCORE: 9/10\nClose to the photo."])
    seen = []
    real_ask = b._ask

    def ask(text, effort, on_text=None, images=(), system=None):
        if not images:
            return real_ask(text, effort, on_text=on_text, images=images, system=system)
        seen.append([i for i in images if i["type"] == "image"])
        return next(answers)
    monkeypatch.setattr(b, "_ask", ask)
    monkeypatch.setattr(LC, "look_object", lambda b, o, ok: ok)
    b._run()
    assert b.phase == "done", b.error
    assert len(seen) == 2 and len(seen[0]) == 3            # photo-camera view, opened, from above
    assert b.camera == {"height": 1.5, "pitch": -15.0, "fov": 80.0}
    counter = next(p for p in s.placed if catalog.item(p.item)["label"] == "Counter")
    assert abs(counter.pos[0] - b.offset[0] - 0.3) < 1e-6 and abs(counter.pos[1] - b.offset[1] - 1.6) < 1e-6
    assert any(catalog.item(p.item)["label"] == "Stool" for p in s.placed)
    assert b.photo_scores == [5, 9]


def test_the_scene_is_usable_while_it_is_polished(tmp_path, monkeypatch):
    """Once placed, the scene is done and plays; the compare rounds run on a copy and each better
    round lands in the live scene, leaving alone what the person moved meanwhile. The view looks
    in from the photo's camera, and the photo keeps that view for a reopened session."""
    from playground import lookcheck as LC
    from playground.sim import PlaygroundSim
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    during = {}

    def user_moves_the_microwave():
        mw = next(p for p in s.placed if catalog.item(p.item)["label"] == "Microwave")
        with s.lock:
            mw.pos = (mw.pos[0] + 0.5, mw.pos[1], mw.pos[2])
            s.rebuild(sync=False)
        during["mw"] = mw.pos

    answers = iter([
        'SCORE: 5/10\nCounter too far left, microwave too, no mug in the photo.\n```json\n{"edits": ['
        '{"do": "move", "id": "o1", "x": 0.3, "y": 1.6}, {"do": "move", "id": "o2", "x": -0.2, "y": 1.5}, '
        '{"do": "remove", "id": "o3"}]}\n```', "SCORE: 9/10\nClose to the photo."])

    def ask(text, effort, on_text=None, images=(), system=None):
        if not text.startswith("COMPARE WITH THE PHOTO"):
            return PS._fake_stream(b, text, on_text) if not images else "SCORE: 9/10"
        if "usable" not in during:
            during["usable"] = (b.phase == "done" and b.polishing and not s.paused and b.sim is not s
                                and not b.status()["active"] and b.status()["usable_s"] is not None)
            user_moves_the_microwave()
        return next(answers)
    monkeypatch.setenv("WETLAB_SCENEGEN_FAKE", "1")
    monkeypatch.setattr(b, "_ask", ask)
    monkeypatch.setattr(LC, "look_object", lambda b, o, ok: ok)
    b._run()
    assert during["usable"] and b.phase == "done" and not b.polishing and b.sim is s
    labels = {catalog.item(p.item)["label"]: p for p in s.placed}
    assert "Mug" not in labels                                      # removed by the round that landed
    c = labels["Counter"]
    assert abs(c.pos[0] - b.offset[0] - 0.3) < 1e-6 and abs(c.pos[1] - b.offset[1] - 1.6) < 1e-6
    assert abs(labels["Microwave"].pos[0] - during["mw"][0]) < 0.02   # where the person put it
    assert set(b.objects) == {c.uid, labels["Microwave"].uid}
    v = b.photo_rec["view"]
    assert v["azimuth"] == 90.0 and abs(v["lookat"][0] - b.offset[0]) < 1e-6 and v["lookat"][1] > b.offset[1]
    b.undo()
    assert not s.placed


def test_a_reopened_photo_scene_looks_in_from_the_photo(tmp_path, monkeypatch):
    from playground import server as SV
    monkeypatch.setattr(SV.PGHandler, "runs_dir", tmp_path, raising=False)
    monkeypatch.setattr(SV.PGHandler, "base_url", "http://localhost", raising=False)
    view = {"lookat": [3.0, 4.5, 1.1], "distance": 3.2, "azimuth": 90.0, "elevation": -12.0}
    sess = SV.new_session("owner", "Photo room", layout={"stations": [], "objects": [],
                                                         "photos": [{"id": "ab12cd34", "view": view}]})
    try:
        c = sess.sim.view
        assert list(c.lookat) == view["lookat"] and c.azimuth == 90.0 and c.elevation == -12.0
        assert sess.layout()["photos"][0]["view"] == view
    finally:
        sess.sim._running = False
        SV.SESSIONS.pop(sess.id, None)


def test_builders_start_while_the_plan_is_still_being_written(tmp_path, monkeypatch):
    """The plan streams in; an item goes to a builder once the plan has moved past the things that
    stand on it (so the counter's builder knows the microwave and mug are separate), and each
    object is tested as soon as it is written."""
    from playground import lookcheck as LC
    from playground.sim import PlaygroundSim
    monkeypatch.setattr(PS, "PER_BUILDER", 2)
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    _, objs = PS.parse_scene(PS.FAKE_SCENE)
    floor = ('<object name="Floor" kind="fixed" x="0" y="1.5" z="0" yaw="0"><mujoco><worldbody><body name="f">'
             '<geom type="box" size="1.5 1.5 0.005" rgba="0.6 0.45 0.3 1" mass="20"/></body></worldbody></mujoco></object>')
    blocks = {o["name"]: o["block"] for o in objs}
    blocks["Floor"] = floor
    blocks["Chair"] = f'<object name="Chair" kind="loose" x="1.2" y="0.8" z="0" yaw="0">{MUG}</object>'
    items = [("Floor", "fixed", 0, 1.5, 0, 3, 3, 0.01), ("Counter", "fixed", 0, 1.5, 0, 1.2, 0.6, 0.9),
             ("Microwave", "fixed", 0.25, 1.5, 0.9, 0.5, 0.36, 0.28), ("Mug", "loose", -0.3, 1.4, 0.9, 0.08, 0.08, 0.1),
             ("Chair", "loose", 1.2, 0.8, 0, 0.45, 0.45, 0.9)]
    rows = [f'<item name="{n}" kind="{k}" x="{x}" y="{y}" z="{z}" yaw="0" w="{w}" d="{d}" h="{h}"/>'
            for n, k, x, y, z, w, d, h in items]
    state = {"plan_done": False}
    asks = []

    def ask(text, effort, on_text=None, images=(), system=None):
        if text.startswith("Plan a sim-ready"):
            out = '<plan title="Small kitchen">'
            for r in rows:
                out += r
                on_text(out)
                time.sleep(0.3)
            state["plan_done"] = True
            return out + "</plan>"
        if text.startswith("Here is the plan"):
            want = re.search(r"ONLY these \d+ objects from the plan: (.*)\.\n", text).group(1).split("; ")
            asks.append((want, state["plan_done"], text))
            return '<scene title="t">' + "".join(blocks[n] for n in want) + "</scene>"
        return "SCORE: 9/10"
    monkeypatch.setattr(b, "_ask", ask)
    monkeypatch.setattr(LC, "LOOK", False)
    b._run()
    assert b.phase == "done" and b.counts["placed"] == 5 and not b.skipped, (b.error, b.skipped)
    early = [w for w, done, _ in asks if not done]
    assert sorted(sum(early, [])) == ["Counter", "Floor", "Microwave", "Mug"]   # while the plan was written
    counter = next(t for w, _, t in asks if "Counter" in w)
    on = counter.split("Built separately")[1]
    assert "Microwave" in on and "Mug" in on and PS.STILL_WRITING.strip()[:30] in counter
    floor = next(p for p in s.placed if catalog.item(p.item)["label"] == "Floor")
    counter = next(p for p in s.placed if catalog.item(p.item)["label"] == "Counter")
    assert counter.pos[2] >= floor.pos[2] + 0.009                   # furniture stands on the floor piece


def test_a_builder_that_leaves_an_object_out_is_asked_again(tmp_path, monkeypatch):
    """Split mode: an object missing from a builder's answer (cut off) is asked for on its own;
    builders get close-ups of their objects cut from the photo."""
    from playground.sim import PlaygroundSim
    monkeypatch.setattr(PS, "PER_BUILDER", 3)
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    _, objs = PS.parse_scene(PS.FAKE_SCENE)
    plan = '<plan title="Small kitchen" camera_height="1.3">' + "".join(
        f'<item name="{o["name"]}" kind="{o["kind"]}" x="0" y="1" z="0" yaw="0" w="0.5" d="0.5" h="0.5" box="0.1 0.1 0.6 0.9"/>'
        for o in objs) + "</plan>"
    asked, crops = [], []

    def ask(text, effort, on_text=None, images=(), system=None):
        if text.startswith("Plan a sim-ready"):
            return plan
        if text.startswith("Here is the plan"):
            want = re.search(r"ONLY these \d+ objects from the plan: (.*)\.\n", text).group(1).split("; ")
            asked.append(want)
            crops.append(sum(i["type"] == "image" for i in images))
            keep = want if len(want) == 1 else want[:-1]      # the first answer is cut off before its last object
            return '<scene title="t">' + "".join(o["block"] for o in objs if o["name"] in keep) + "</scene>"
        return "SCORE: 9/10"
    monkeypatch.setattr(b, "_ask", ask)
    b._run()
    assert b.phase == "done" and b.counts["placed"] == 3 and not b.skipped, b.error
    assert len(asked) == 2 and len(asked[1]) == 1 and crops == [3, 1]
    assert b.camera["height"] == 1.3


def test_furniture_just_off_a_wall_goes_flush_against_it():
    wall = {"name": "Wall (back)", "x": 0.0, "y": 3.0, "yaw": 0.0, "size": [6.0, 0.12, 2.6], "fixed": True}
    cab = {"name": "Base cabinet", "x": 1.0, "y": 2.5, "yaw": math.radians(8), "size": [0.8, 0.6, 0.9], "fixed": True}
    far = {"name": "Island", "x": 0.0, "y": 1.2, "yaw": 0.0, "size": [2.0, 1.0, 0.9], "fixed": True}
    win = {"name": "Window", "x": 0.0, "y": 2.9, "yaw": 0.0, "size": [2.0, 0.1, 1.4], "fixed": True}
    mug = {"name": "Mug", "x": 1.0, "y": 2.6, "yaw": 0.0, "size": [0.1, 0.1, 0.1], "fixed": False}
    assert PS.snap_to_walls([wall, cab, far, win, mug]) == 1
    assert abs(cab["y"] - (3.0 - 0.06 - 0.3 - 0.004)) < 1e-6 and abs(cab["yaw"]) < 1e-9 and cab["x"] == 1.0
    assert far["y"] == 1.2 and win["y"] == 2.9 and mug["y"] == 2.6
    cup = {"name": "Cup", "x": 1.0, "y": 2.4, "z": 0.9, "yaw": 0.0, "size": [0.1, 0.1, 0.1], "fixed": False}
    cab2 = {"name": "Counter", "x": -1.5, "y": 2.4, "z": 0.0, "yaw": 0.0, "size": [1.0, 0.6, 0.9], "fixed": True}
    cup["x"] = -1.5
    PS.snap_to_walls([wall, cab2, cup])
    assert abs(cup["y"] - 2.4 - (cab2["y"] - 2.4)) < 1e-9 and cab2["y"] > 2.6   # the cup went with the counter


def test_a_model_that_stops_answering_part_way_leaves_a_warning(tmp_path, monkeypatch):
    """A key that runs out of credit mid-build: what was made goes in, and the build says why the
    rest is missing (not a silent half scene)."""
    from playground.sim import PlaygroundSim
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    _, objs = PS.parse_scene(PS.FAKE_SCENE)
    plan = '<plan title="Small kitchen">' + "".join(
        f'<item name="{o["name"]}" kind="{o["kind"]}" x="0" y="1" z="0" yaw="0" w="0.5" d="0.5" h="0.5"/>' for o in objs) + "</plan>"

    def ask(text, effort, on_text=None, images=(), system=None):
        if text.startswith("Plan a sim-ready"):
            return plan
        if text.startswith("Here is the plan") and "Mug" in text.split("ONLY these")[1].split("\n")[0]:
            raise PS.ModelError("the model's company said no (400: Your credit balance is too low)")
        if text.startswith("Here is the plan"):
            return '<scene title="t">' + "".join(o["block"] for o in objs if o["name"] != "Mug") + "</scene>"
        return "SCORE: 9/10"
    monkeypatch.setattr(b, "_ask", ask)
    monkeypatch.setattr(PS, "PER_BUILDER", 1)
    b._run()
    st = b.status()
    assert st["phase"] == "done" and st["counts"]["placed"] == 2 and st["skipped"] == ["Mug"]
    assert st["warning"].startswith("1 of 3 objects couldn't be made: the model's company said no") and "credit" in st["warning"]


def test_a_chatgpt_login_due_for_refresh_is_refreshed_by_one_call_at_a_time(monkeypatch):
    """ChatGPT refresh tokens work once: calls on a login about to be refreshed go one by one,
    each with the login as stored when its turn comes (the first call keeps the refreshed one)."""
    import threading
    import time as _t
    from datetime import datetime, timedelta, timezone
    old = json.dumps({"tokens": {"refresh_token": "r1"}, "last_refresh": (datetime.now(timezone.utc) - timedelta(days=9)).isoformat()})
    new = json.dumps({"tokens": {"refresh_token": "r2"}, "last_refresh": datetime.now(timezone.utc).isoformat()})
    assert PS.refresh_due(old) and not PS.refresh_due(new) and PS.refresh_due("not json")
    store = {"login": old}
    monkeypatch.setattr(PS.SG, "_cred", lambda provider, public: ("chatgpt", store["login"]))
    used, at_once, busy = [], [], [0]

    def codex(model, system, content, login, effort, on_think, on_text, stopped):
        busy[0] += 1
        at_once.append(busy[0])
        used.append(json.loads(login)["tokens"]["refresh_token"])
        _t.sleep(0.05)
        store["login"] = new                     # Codex refreshed it and the new file was kept
        busy[0] -= 1
        return "ok"
    monkeypatch.setattr(PS, "_codex_stream", codex)
    ts = [threading.Thread(target=PS.ask_stream, args=("gpt-6.2-astra", [{"type": "text", "text": "x"}], False, "low",
                                                        lambda t: None, lambda t: None, lambda: False)) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert used[0] == "r1" and used.count("r1") == 1 and max(at_once) <= 2


def test_parts_on_names_what_is_built_separately():
    from playground import sceneplan as SP
    items = [dict(name="Island", x="0", y="3", z="0", yaw="30", w="2.4", d="1.0", h="0.9"),
             dict(name="Island tap", x="0.3", y="3.1", z="0.9", yaw="0", w="0.2", d="0.2", h="0.3"),
             dict(name="Wall (back)", x="0", y="3", z="0", yaw="0", w="8", d="0.1", h="3"),
             dict(name="Stool", x="2.5", y="3", z="0", yaw="0", w="0.4", d="0.4", h="0.7")]
    assert SP.parts_on(items, "Island") == ["Island tap"]
    assert SP.parts_on(items, "Stool") == []
    text = PS._separate(items, items[:1])
    assert "Island tap" in text and "Stool" not in text


def test_matching_things_are_made_once_and_copied(tmp_path, monkeypatch):
    """A plan item with same_as is not built: the tested model of the one it copies is placed again."""
    from playground.sim import PlaygroundSim
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    _, objs = PS.parse_scene(PS.FAKE_SCENE)
    plan = ('<plan title="Small kitchen">' + "".join(
        f'<item name="{o["name"]}" kind="{o["kind"]}" x="{o["x"]}" y="{o["y"]}" z="{o["z"]}" yaw="0" '
        f'w="0.5" d="0.5" h="0.5" box="0.1 0.1 0.6 0.9"/>' for o in objs)
        + '<item name="Mug 2" same_as="Mug" x="-0.15" y="1.4" z="0.9" yaw="90"/>'
        + '<item name="Mug 3" same_as="Mug" x="-0.3" y="1.65" z="0.9" yaw="0"/></plan>')
    asked = []

    def ask(text, effort, on_text=None, images=(), system=None):
        if text.startswith("Plan a sim-ready"):
            return plan
        if text.startswith("Here is the plan"):
            want = re.search(r"ONLY these \d+ objects from the plan: (.*)\.\n", text).group(1).split("; ")
            asked.extend(want)
            return '<scene title="t">' + "".join(o["block"] for o in objs if o["name"] in want) + "</scene>"
        return "SCORE: 9/10"
    monkeypatch.setattr(b, "_ask", ask)
    b._run()
    assert b.phase == "done" and not b.skipped, b.error
    assert sorted(asked) == ["Counter", "Microwave", "Mug"]            # copies aren't built
    assert b.counts["placed"] == 5 and b.counts["made"] == 3
    _, items, _ = PS.parse_plan(plan)
    assert items[-1]["w"] == "0.5" and [i["name"] for i in PS.SP.originals(items)] == ["Counter", "Microwave", "Mug"]


def test_an_object_rebuilt_in_the_same_spot_replaces_the_old_one(tmp_path, monkeypatch):
    """The compare round writes a microwave again where one stands but forgets to remove the old
    one: the new one replaces it, so there aren't two microwaves inside each other."""
    from playground import lookcheck as LC
    from playground.sim import PlaygroundSim
    s = PlaygroundSim(placed=[], stations=[])
    b = _build(tmp_path, s)
    micro = next(o for o in PS.parse_scene(PS.FAKE_SCENE)[1] if o["name"] == "Microwave")["block"]
    answers = iter([f'SCORE: 6/10\nThe microwave door reads as solid.\n<scene title="additions" objects="1">{micro}</scene>',
                    "SCORE: 9/10\nClose."])
    real_ask = b._ask

    def ask(text, effort, on_text=None, images=(), system=None):
        if not images:
            return real_ask(text, effort, on_text=on_text, images=images, system=system)
        return next(answers)
    monkeypatch.setattr(b, "_ask", ask)
    monkeypatch.setattr(LC, "look_object", lambda b, o, ok: ok)
    b._run()
    assert b.phase == "done", b.error
    assert sum(catalog.item(p.item)["label"] == "Microwave" for p in s.placed) == 1
    assert sum(catalog.item(p.item)["label"] == "Counter" for p in s.placed) == 1
