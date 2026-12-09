"""Share one robot: the link opens the visitor's own copy of the scene as it was when shared,
focused on that robot. The copy is locked (nothing can be moved, added, deleted, renamed, copied
out or shared on); only that robot can be picked and given tasks; the sharer's scene is untouched.
Runs in a visitor's copy happen in the visitor's own lab, so they use the visitor's own keys."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from playground import server as S
from playground import world as W

PORT = 8796


def _req(path, body=None, bid="ownerbrowser1"):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", method="GET" if body is None else "POST",
                               data=None if body is None else json.dumps(body).encode(),
                               headers={"X-Browser-Id": bid, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as f:
            return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    # two robots with no table (the object library isn't needed); put back after these tests
    was = W.default_stations
    W.default_stations = lambda: [W.Station("st1", "franka", (0.0, 0.0), 0.0, "Robot 1", "bare"),
                                  W.Station("st2", "ur5e", (2.0, 0.0), 0.0, "Robot 2", "bare")]
    runs = tmp_path_factory.mktemp("runs")
    threading.Thread(target=S.main, args=(["--port", str(PORT), "--robot-port", str(PORT + 1), "--no-browser",
                                           "--runs", str(runs)],), daemon=True).start()
    for _ in range(240):
        try:
            if _req("/pg/sessions?starter=1")[1].get("mine"):
                break
        except OSError:
            pass
        time.sleep(0.5)
    sid = _req("/pg/sessions?starter=1")[1]["mine"][0]["id"]
    _req(f"/s/{sid}/pg/drafts", {"tasks": {"st2": "wave hello"}, "models": {}})
    st, out = _req(f"/s/{sid}/pg/station/share", {"uid": "st2"})
    assert st == 200 and out["ok"], out
    tok = out["link"].split("?robot=")[1]
    st, out = _req("/pg/sessions/robot", {"token": tok}, bid="visitorbrowser2")
    assert out["ok"], out
    yield {"owner": sid, "copy": out["id"], "token": tok}
    W.default_stations = was


def test_visitor_gets_a_locked_copy_of_that_robot(lab):
    _, sc = _req(f"/s/{lab['copy']}/pg/scene", bid="visitorbrowser2")
    assert sc["session"]["mine"] and sc["session"]["tryout"]["uid"] == "st2"
    assert [r["id"] for r in sc["robots"]] == ["st2"] and sc["active"] == "st2"
    assert sc["unsent"]["st2"]["task"] == "wave hello"     # the sharer's typed task comes along
    assert sc["share"] is None
    # the same link again: the same copy, not another
    assert _req("/pg/sessions/robot", {"token": lab["token"]}, bid="visitorbrowser2")[1]["id"] == lab["copy"]


def test_the_copy_cannot_be_edited(lab):
    c = f"/s/{lab['copy']}"
    for p, b in [("/pg/station/rotate", {"uid": "st2", "degrees": 90}), ("/pg/station/remove", {"uid": "st2"}),
                 ("/pg/station/rename", {"uid": "st2", "name": "x"}), ("/pg/station/share", {"uid": "st2"}),
                 ("/pg/session/rename", {"name": "x"}), ("/pg/settings", {}), ("/pg/clear", {}),
                 ("/pg/station/add", {"u": 0.5, "v": 0.5})]:
        assert _req(c + p, b, bid="visitorbrowser2")[0] == 403, p
    assert _req(c + "/pg/layout", bid="visitorbrowser2")[0] == 403
    assert not _req("/pg/sessions/new", {"from": lab["copy"]}, bid="visitorbrowser2")[1]["ok"]


def test_only_the_shared_robot_runs(lab):
    c = f"/s/{lab['copy']}"
    assert not _req(c + "/pg/station/select", {"uid": "st1"}, bid="visitorbrowser2")[1]["ok"]
    assert not _req(c + "/pg/play", {"task": "x", "station": "st1"}, bid="visitorbrowser2")[1]["ok"]
    assert _req(c + "/pg/station/select", {"uid": "st2"}, bid="visitorbrowser2")[1]["ok"]
    assert _req(c + "/pg/play", {}, bid="visitorbrowser2")[1]["ok"]       # physics on and off
    assert _req(c + "/pg/pause", {}, bid="visitorbrowser2")[1]["ok"]


def test_the_sharers_scene_is_untouched_and_still_editable(lab):
    _, sc = _req(f"/s/{lab['owner']}/pg/scene")
    assert [r["id"] for r in sc["robots"]] == ["st1", "st2"] and sc["session"]["tryout"] is None
    assert _req(f"/s/{lab['owner']}/pg/station/rename", {"uid": "st2", "name": "Arm B"})[1]["ok"]


def test_a_wrong_link(lab):
    out = _req("/pg/sessions/robot", {"token": "nonexistenttoken123"}, bid="visitorbrowser2")[1]
    assert not out["ok"]
