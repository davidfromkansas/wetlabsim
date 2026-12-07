"""A robot's new run starts with an empty Chat and Files panel: the last run's messages and folder
don't show while the new one gets going (they stay in Past runs). And the last run is fully
recorded before its panel is emptied."""
import subprocess
import sys
import threading
import time

from playground import server as PS


def _runner(tmp_path, monkeypatch):
    monkeypatch.setattr(PS, "_needs", lambda m: "")
    monkeypatch.setattr(PS.ACCT, "credential_for", lambda agent: ("key", ""))
    monkeypatch.setattr(PS, "ROBOT_API_URL", "")
    real = subprocess.Popen
    # Stand-in for run_agent: a process that runs a moment and ends.
    monkeypatch.setattr(PS.subprocess, "Popen",
                        lambda cmd, **kw: real([sys.executable, "-c", "import time; time.sleep(0.3)"], **kw))
    return PS.Runner("http://127.0.0.1:1/st/x", tmp_path)


def _wait_idle(r):
    for _ in range(100):
        if not r.active() and r.recorded.is_set():
            return
        time.sleep(0.05)
    raise AssertionError("run never ended")


def test_new_run_starts_with_empty_panel(tmp_path, monkeypatch):
    r = _runner(tmp_path, monkeypatch)
    model = PS.MODELS[0]["id"]
    r.start("first task", model, "site")
    # what the first run's agent posted: its details, steps and folder
    r.board.run = {"run_id": "run-1", "workspace": str(tmp_path), "cost_usd": 0.4}
    r.board.trace = [{"kind": "says", "text": "DONE.", "t": 1.0}]
    _wait_idle(r)
    assert r.board.trace and r.board.run["run_id"] == "run-1"    # kept until the next run starts
    r.start("second task", model, "site")
    assert r.board.trace == [] and r.board.run == {}
    assert r.status()["task"] == "second task"
    _wait_idle(r)


def test_last_run_recorded_before_panel_empties(tmp_path, monkeypatch):
    r = _runner(tmp_path, monkeypatch)
    model = PS.MODELS[0]["id"]
    seen, go = [], threading.Event()

    def on_done(runner):
        go.wait(5)                                   # recording takes a while
        seen.append((runner.board.run.get("run_id"), len(runner.board.trace)))
    r.on_done = on_done
    r.start("first task", model, "site")
    r.board.run = {"run_id": "run-1"}
    r.board.trace = [{"kind": "says", "text": "hi", "t": 1.0}]
    while r.active():
        time.sleep(0.05)
    threading.Timer(0.5, go.set).start()
    r.start("second task", model, "site")            # pressed while the first is being recorded
    assert seen == [("run-1", 1)]
    assert r.board.trace == []
    r.on_done = None
    _wait_idle(r)
