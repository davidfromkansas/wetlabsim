"""The MuJoCo Playground: a local web page to build a scene and let an AI drive the robot.

    python -m playground.server            # then open http://localhost:8780

It serves the robot cell's own endpoints (so wetlabsim.robot.Robot, the MCP tools and
wetlabsim.run_agent work unchanged) plus the playground's page and its /pg/ endpoints:
the main view, the object library, placing and moving things, play and pause, and
starting a run with Claude Code or Codex on the user's own login.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import secrets
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import ThreadingHTTPServer

from wetlabsim import menagerie_arms as _MA
from wetlabsim import robot_api as RA
from wetlabsim import tasks as WT
from wetlabsim.server import Handler, RunBoard
from wetlabsim.sim import RobotError, RobotView

from . import accounts as ACCT
from . import catalog, site, tasktitle
from . import conveyor as CV
from . import labs as LABS
from . import libero as LB
from . import wetrobo as WR
from . import savestore as SAVE
from . import scene3d as S3
from . import aimade as AI
from . import photoscene as PS
from . import scenegen as SG
from . import settings as ST
from . import wetlab as WL
from .bench import LiberoScores
from .sim import PlaygroundSim

HERE = pathlib.Path(__file__).parent
PAGE = HERE / "static" / "index.html"


_PAGE_CACHE: dict = {}


def _page() -> bytes:
    """The page, with the 3D view's scripts named by their content: a browser that cached an older
    view3d.js (an hour, like every static file) loads the new one as soon as it changes. Made once
    per change of the files (it is asked for on every page load)."""
    import hashlib
    names = ("view3d.js", "runpanel.js", "scenesettings.js", "results.js", "runpage.js", "gallery.js", "scenegen.js", "mobile.js")
    stamp = tuple((HERE / "static" / n).stat().st_mtime_ns for n in names) + (PAGE.stat().st_mtime_ns,)
    if _PAGE_CACHE.get("stamp") == stamp:
        return _PAGE_CACHE["page"]
    page = PAGE.read_bytes()
    for name in names:
        v = hashlib.sha1((HERE / "static" / name).read_bytes()).hexdigest()[:12]
        page = page.replace(f"/pg/static/{name}?v=HASH".encode(), f"/pg/static/{name}?v={v}".encode())
    _PAGE_CACHE.update(stamp=stamp, page=page)
    return page
ROBOT_API_URL = ""      # set when the robot API listener is running (main)
MODEL_PROXY = False     # whether the model proxy is running here (main)
TIME_LIMIT = 180.0     # seconds: a run's default time limit (Wet Lab sets its own)
# The public site (main --public): Claude (and Devin, with an org key) only, free play only,
# every run capped, the AI in a cloud sandbox, a few runs at once with a queue.
PUBLIC = False
FRONT = False               # the public site's front: hands out labs, lists live runs and past runs
MAX_ACTIVE = 15             # runs at once per account on the public site; more wait in a queue
LOCAL_PARALLEL = 15         # Run task N times on this computer: robots side by side at most
RUN_LAUNCHER = "local"      # where agents run (wetlabsim.launchers)
AGENT_ROBOT_URL = ""        # the robot API as agents outside this machine reach it ("" = ROBOT_API_URL)
FREE_TIME_LIMIT = 0.0  # free play: no limit, the run goes until the AI finishes or you stop it

# Every model the agent runner can drive, by the CLI that runs it (for Devin, Cognition's own
# models; Devin's Claude and GPT models are here through Claude Code and Codex).
# "needs": a plan this machine's account doesn't have (checked 2026-11-09: Devin Free runs only
# SWE-2 Flash Medium and SWE-1.6 Slow). Devin would quietly run its default model instead, so
# these are shown but can't be started. The ids "claude" and "codex"
# are kept from the first two entries so earlier results stay on the scoreboards.
MODELS = [
    {"id": "claude", "label": "Claude Opus 5.5", "via": "Claude Code", "agent": "claude", "model": "opus",
     "provider": "anthropic"},
    {"id": "claude-fable-5-1", "label": "Claude Fable 5.1", "via": "Claude Code", "agent": "claude",
     "model": "claude-fable-5-1", "provider": "anthropic"},
    {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5", "via": "Claude Code", "agent": "claude",
     "model": "claude-sonnet-5-5", "provider": "anthropic"},
    {"id": "claude-haiku-5-5", "label": "Claude Haiku 5.5", "via": "Claude Code", "agent": "claude",
     "model": "claude-haiku-5-5", "provider": "anthropic"},
    {"id": "codex", "label": "GPT-6 Astra", "via": "Codex CLI", "agent": "codex", "model": "gpt-6-astra",
     "provider": "openai"},
    {"id": "gpt-6.2-astra", "label": "GPT-6.2 Astra", "via": "Codex CLI", "agent": "codex", "model": "gpt-6.2-astra",
     "provider": "openai"},
    {"id": "gpt-6.2-sol", "label": "GPT-6.2 Sol", "via": "Codex CLI", "agent": "codex", "model": "gpt-6.2-sol",
     "provider": "openai"},
    {"id": "gpt-6.1-sol", "label": "GPT-6.1 Sol", "via": "Codex CLI", "agent": "codex", "model": "gpt-6.1-sol",
     "provider": "openai"},
    {"id": "gpt-6.1-terra", "label": "GPT-6.1 Terra", "via": "Codex CLI", "agent": "codex", "model": "gpt-6.1-terra",
     "provider": "openai"},
    {"id": "gpt-6-sol", "label": "GPT-6 Sol", "via": "Codex CLI", "agent": "codex", "model": "gpt-6-sol",
     "provider": "openai"},
    {"id": "gpt-6-luna", "label": "GPT-6 Luna", "via": "Codex CLI", "agent": "codex", "model": "gpt-6-luna",
     "provider": "openai"},
    {"id": "gpt-5.6-sol", "label": "GPT-5.6 Sol", "via": "Codex CLI", "agent": "codex", "model": "gpt-5.6-sol",
     "provider": "openai"},
    {"id": "gpt-5.6-terra", "label": "GPT-5.6 Terra", "via": "Codex CLI", "agent": "codex", "model": "gpt-5.6-terra",
     "provider": "openai"},
    {"id": "gpt-5.6-luna", "label": "GPT-5.6 Luna", "via": "Codex CLI", "agent": "codex", "model": "gpt-5.6-luna",
     "provider": "openai"},
    # Gemini through Google's Antigravity CLI, on a Gemini API key (each model at high effort).
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon", "via": "Antigravity", "agent": "antigravity",
     "model": "gemini-4-neon-high", "provider": "google", "needs": "a Gemini API key"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon", "via": "Antigravity", "agent": "antigravity",
     "model": "gemini-4-carbon-high", "provider": "google", "needs": "a Gemini API key"},
    {"id": "gemini-4-hydrogen", "label": "Gemini 4 Hydrogen", "via": "Antigravity", "agent": "antigravity",
     "model": "gemini-4-hydrogen-high", "provider": "google", "needs": "a Gemini API key"},
    {"id": "swe-2-max", "label": "SWE-2 Max", "via": "Devin", "agent": "devin", "model": "swe-2-max",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-high", "label": "SWE-2 High", "via": "Devin", "agent": "devin", "model": "swe-2-high",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-medium", "label": "SWE-2 Medium", "via": "Devin", "agent": "devin", "model": "swe-2-medium",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-max-lightning", "label": "SWE-2 Max Lightning", "via": "Devin", "agent": "devin", "model": "swe-2-max-lightning",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-high-lightning", "label": "SWE-2 High Lightning", "via": "Devin", "agent": "devin", "model": "swe-2-high-lightning",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-medium-lightning", "label": "SWE-2 Medium Lightning", "via": "Devin", "agent": "devin", "model": "swe-2-medium-lightning",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-flash-max", "label": "SWE-2 Flash Max", "via": "Devin", "agent": "devin", "model": "swe-2-flash-max",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-flash-high", "label": "SWE-2 Flash High", "via": "Devin", "agent": "devin", "model": "swe-2-flash-high",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-2-flash-medium", "label": "SWE-2 Flash Medium", "via": "Devin", "agent": "devin", "model": "swe-2-flash-medium",
     "provider": "cognition"},
    {"id": "swe-1-7", "label": "SWE-1.7 Max", "via": "Devin", "agent": "devin", "model": "swe-1-7",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-1-7-medium", "label": "SWE-1.7 Medium", "via": "Devin", "agent": "devin", "model": "swe-1-7-medium",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-1-6", "label": "SWE-1.6", "via": "Devin", "agent": "devin", "model": "swe-1-6",
     "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "swe-1-6-slow", "label": "SWE-1.6 Slow", "via": "Devin", "agent": "devin", "model": "swe-1-6-slow",
     "provider": "cognition"},
    {"id": "adaptive", "label": "Adaptive", "via": "Devin", "agent": "devin", "model": "adaptive",
     "provider": "cognition",
     "needs": "Devin Pro"},
    # Devin Fusion: a frontier "lead" model plans and checks the work, a cheaper "sidekick" does
    # it (docs.devin.ai/cli/fusion). Ids as Devin's own ACP session/new lists them; paid plans only.
    {"id": "fusion-opus-5-5", "label": "Fusion: Opus 5.5 + SWE-2", "via": "Devin", "agent": "devin",
     "model": "fusion-claude-opus-5-5-medium-sidekick-swe-2-medium", "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "fusion-fable-5-2", "label": "Fusion: Fable 5.2 + SWE-2.1", "via": "Devin", "agent": "devin",
     "model": "fusion-claude-fable-5-2-medium-sidekick-swe-2-1-medium", "provider": "cognition",
     "needs": "Devin Pro"},
    {"id": "fusion-gpt-6-2-sol", "label": "Fusion: GPT-6.2 Sol + SWE-2 High", "via": "Devin", "agent": "devin",
     "model": "fusion-gpt-6-2-sol-high-sidekick-swe-2-high", "provider": "cognition",
     "needs": "Devin Pro"},
    # TypeSafe's decision model: no code, one move per answer (wetlabsim/jev_agent.py). Pinned to a
    # version so runs stay comparable when "jev-latest" moves on.
    {"id": "jev-1.14", "label": "Jev 1.14", "via": "TypeSafe", "agent": "jev", "model": "jev-1.14.0",
     "provider": "typesafe", "needs": "a Jev API key (JEV_API_KEY)"},
]
# A Devin organization's API key (a service user's, in DEVIN_API_KEY) runs every Devin model.
# Without one, Devin runs as this machine's own login, with that plan's limits ("needs").
DEVIN_ORG = bool(os.environ.get("DEVIN_API_KEY"))
# A TypeSafe API key (JEV_API_KEY, or TYPESAFE_API_KEY as TypeSafe's docs name it) runs Jev.
JEV_KEY = bool(os.environ.get("JEV_API_KEY") or os.environ.get("TYPESAFE_API_KEY"))
# A Gemini API key (GEMINI_API_KEY) runs the Gemini models; Antigravity has no other way here.
GEMINI_KEY = bool(os.environ.get("GEMINI_API_KEY"))


def _needs(m: dict) -> str:
    # The public site runs every model on the owner's own key (General settings, Connections),
    # and locally a key saved there does the same.
    if PUBLIC or (m["agent"] == "devin" and DEVIN_ORG) or (m["agent"] == "jev" and JEV_KEY) \
            or (m["agent"] == "antigravity" and GEMINI_KEY):
        return ""
    if m["agent"] in ("devin", "jev", "antigravity") and ACCT.AGENT_PROVIDER[m["agent"]] in ACCT.connected():
        return ""
    return m.get("needs", "")


def _site_agents() -> set:
    """The agents the public site runs, each on the lab owner's own key for its company."""
    return set(ACCT.AGENT_PROVIDER)


def _usable(m: dict) -> bool:
    """Whether a run on this model can start here: on the public site, only with the owner's
    key for its company saved."""
    return not PUBLIC or ACCT.AGENT_PROVIDER.get(m["agent"]) in ACCT.connected()


class Runner:
    """One agent run at a time on one robot: wetlabsim.run_agent in its own process, against
    this server (url: that robot's API)."""

    def __init__(self, url: str, runs: pathlib.Path, docs: str = "standard"):
        self.url, self.runs, self.docs = url, runs, docs
        self.board = RunBoard()
        self.proc: subprocess.Popen | None = None
        self.info: dict = {}
        self.lock = threading.Lock()
        self.on_done = None        # called with this runner once a run's process has ended

    def active(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, task: str, model_id: str, site_text: str | None, time_limit: float = TIME_LIMIT,
              extra: list[str] | None = None) -> dict:
        # The last run must be in its Results list (and the database) before its chat goes.
        done = getattr(self, "recorded", None)
        if done is not None and threading.current_thread() is not getattr(self, "ender", None):
            done.wait(30)
        with self.lock:
            if self.active():
                raise RobotError("a run is already going; stop it first")
            mdl = next((m for m in MODELS if m["id"] == model_id), None)
            if mdl is None:
                raise RobotError(f"unknown model {model_id!r}")
            if _needs(mdl):
                raise RobotError(f"{mdl['label']} needs {_needs(mdl)} on this machine's account")
            cmd = [sys.executable, "-m", "wetlabsim.run_agent", "--agent", mdl["agent"], "--task", task,
                   "--url", self.url, "--runs", str(self.runs), "--time-limit", str(time_limit),
                   "--docs", self.docs, *(extra or [])]
            if site_text is not None:     # None: the bench's own site sheet (Wet Lab mode)
                sitef = pathlib.Path(tempfile.mkdtemp(prefix="playground-site-")) / "SITE.md"
                sitef.write_text(site_text)
                cmd += ["--site-file", str(sitef)]
            if mdl["model"]:
                cmd += ["--model", mdl["model"]]
            self.runs.mkdir(parents=True, exist_ok=True)
            # Each run its own log (runs going at once on several robots mustn't read each
            # other's errors).
            (self.runs / "runner-logs").mkdir(exist_ok=True)
            self.log_path = self.runs / "runner-logs" / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}.log"
            log = open(self.log_path, "a")
            env = dict(os.environ)
            # The owner's own key for this model's company (General settings), if one is saved.
            # The public site has no other: without one the run can't start.
            try:
                kind, key = ACCT.credential_for(mdl["agent"])
            except RuntimeError as e:
                raise RobotError(f"couldn't get your {mdl['via']} key: {e}") from None
            if PUBLIC and not key:
                raise RobotError(f"connect your {ACCT.PROVIDERS[ACCT.AGENT_PROVIDER[mdl['agent']]]['label']} "
                                 "API key in Settings > General to run this model")
            self.token = None
            if ROBOT_API_URL:
                # The agent gets the robot API and a token for this robot, for this run only.
                self.token = RA.TOKENS.issue(urllib.parse.urlparse(self.url).path, run=task[:60])
                env["WETLAB_ROBOT_TOKEN"] = self.token
                cmd += ["--robot-url", AGENT_ROBOT_URL or ROBOT_API_URL, "--launcher", RUN_LAUNCHER]
            login_dir = None
            if key and kind == "chatgpt":
                # A ChatGPT sign-in (Codex only): Codex's login file goes to the agent's Codex for
                # this run (WETLAB_CODEX_AUTH_DIR), and comes back there afterwards in case Codex
                # refreshed its tokens; it's kept again when the run ends.
                login_dir = pathlib.Path(tempfile.mkdtemp(prefix="wetlab-codex-auth-"))
                os.chmod(login_dir, 0o700)
                (login_dir / "auth.json").touch(mode=0o600)
                (login_dir / "auth.json").write_text(key)
                env["WETLAB_CODEX_AUTH_DIR"] = str(login_dir)
                for k in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
                    env.pop(k, None)
            elif key:
                proxied = MODEL_PROXY and self.token and mdl["agent"] in ("claude", "codex", "antigravity")
                if proxied:
                    # Claude Code, Codex and Antigravity reach their company through the model proxy, which adds
                    # the key: the agent never holds it.
                    from . import model_proxy
                    model_proxy.KEYS[self.token] = {ACCT.AGENT_PROVIDER[mdl["agent"]]: key}
                else:
                    env[{"claude": "ANTHROPIC_API_KEY", "codex": "OPENAI_API_KEY", "devin": "DEVIN_API_KEY",
                         "jev": "JEV_API_KEY", "antigravity": "GEMINI_API_KEY"}[mdl["agent"]]] = key
                    if mdl["agent"] == "codex":
                        env["CODEX_API_KEY"] = key
            # A new run starts with an empty Chat and Files panel: the last run's messages and
            # folder stay in Past runs, not here while this one gets going.
            self.board.run = {}
            self.board.trace = []
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True, cwd=str(HERE.parent), env=env)
            proc, tok = self.proc, getattr(self, "token", None)
            slot = getattr(self, "slot", None)
            recorded = self.recorded = threading.Event()
            def _ended():
                try:
                    _finish()
                finally:
                    recorded.set()
            def _finish():
                proc.wait()
                self.info["ended"] = time.time()
                if login_dir:
                    try:
                        after = (login_dir / "auth.json").read_text()
                        if after != key:
                            ACCT.update_login("openai", after)
                    except (OSError, RuntimeError) as e:
                        print("could not keep the refreshed ChatGPT sign-in:", e)
                    shutil.rmtree(login_dir, ignore_errors=True)
                RA.TOKENS.revoke(tok)
                if MODEL_PROXY and tok:
                    from . import model_proxy
                    model_proxy.KEYS.pop(tok, None)
                LABS.free_slot(slot)
                if self.on_done:
                    try:
                        self.on_done(self)
                    except Exception as e:  # noqa: BLE001
                        print("could not record the run:", e)
            self.ender = threading.Thread(target=_ended, daemon=True)
            self.ender.start()
            self.info = info = {"model": mdl, "task": task, "started": time.time(), "time_limit": time_limit,
                                "status": "starting"}
            # The task's short name (under six words) for the run tag and the Gallery: it stays
            # with this run's info, so it lasts after the run and goes when the next one starts.
            try:
                own = ACCT.key_for("claude")
            except RuntimeError:
                own = ""
            tasktitle.make(task, own, PUBLIC, lambda t: info.__setitem__("title", t))
            return self.status()

    def stop(self):
        with self.lock:
            if self.active():
                try:
                    os.killpg(self.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                self.info["status"] = "stopped"
            RA.TOKENS.revoke(getattr(self, "token", None))

    def status(self) -> dict:
        if not self.info:
            return {"active": False}
        out = {k: v for k, v in self.info.items()}
        out["active"] = self.active()
        out["elapsed"] = round(time.time() - self.info["started"], 1)
        if not out["active"] and self.proc is not None and out["status"] not in ("stopped",):
            # The runner exits cleanly even when the agent itself failed (it couldn't reach its
            # API, say); the run's own status says so.
            rs = (getattr(self, "board", None) and self.board.run.get("status")) or ""
            out["status"] = ("error" if self.proc.returncode != 0 or rs == "agent_error"
                             else "time_limit" if rs == "time_limit" else "finished")
            out["exit_code"] = self.proc.returncode
            if out["status"] == "error":
                out["error_text"] = self.error_text()
        return out

    def error_text(self) -> str:
        """Why a run failed, in the runner's or the agent's own words: the agent's last error
        message if it reported one, else the end of what the runner printed."""
        run_id = self.board.run.get("run_id") if getattr(self, "board", None) else None
        tr = self.runs / run_id / "transcript.jsonl" if run_id else None
        if tr and tr.exists():
            for line in reversed(tr.read_text(errors="ignore").splitlines()[-200:]):
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = (o.get("is_error") and o.get("result")) or (o.get("type") == "error" and o.get("message")) \
                    or (isinstance(o.get("error"), str) and o["error"]) \
                    or (isinstance(o.get("error"), dict) and o["error"].get("message"))
                if msg:
                    return str(msg)[:600]
        try:
            with open(getattr(self, "log_path", None) or os.devnull, errors="ignore") as f:
                lines = [l.strip() for l in f.read().splitlines() if l.strip()]
        except OSError:
            return ""
        lines = [l for l in lines if not l.startswith(("Make a video", "Run ", "Done in "))]
        return "\n".join(lines[-6:])[:600]


# What a robot is doing now, for the tag over it: the run's newest step, or the arm moving.
DOING = {"thinks": "thinking", "says": "thinking", "decides": "thinking", "output": "thinking", "tool": "thinking",
         "runs": "running", "writes": "writing", "reads": "reading", "looks": "looking"}


def _run_live(sess: "Session", uid: str) -> dict:
    """A robot's run as its tag shows it: time, tokens, dollars (when known) and what it is doing."""
    r = sess.runners.get(uid)
    if r is None or not r.info:
        return {}
    run = r.board.run or {}
    out = {"tokens": run.get("tokens") or 0, "cost_usd": run.get("cost_usd"), "run_id": run.get("run_id")}
    if r.active():
        tr = r.board.trace
        doing = DOING.get(tr[-1]["kind"], "thinking") if tr else "thinking"
        arm = sess.sim.arms.get(uid)
        if arm is not None and arm.motion is not None and not arm.motion.done.is_set():
            doing = "moving"
        out["doing"] = doing
    return out


def _run_timeline(sess: "Session", uid: str, run_id: str = "") -> dict:
    """A robot's latest run (live or finished), or one of its past runs (run_id), as rows,
    flags, spend and its result: see wetlabsim/timeline.py. Pictures at any moment come from
    the robot's camera/<name>.jpg?t=."""
    from wetlabsim import timeline as TL
    r = sess.runners.get(uid)
    run = dict(r.board.run) if r else {}
    if run_id and run_id != run.get("run_id"):
        return _past_timeline(sess, uid, run_id)
    if not run.get("run_id"):
        return {"ok": False, "error": "this robot has no run yet"}
    st = r.status()
    live = bool(st.get("active"))
    run_dir = r.runs / run["run_id"]
    arm = sess.sim.arms.get(uid)
    now = float(sess.sim.d.time)
    start = float(run.get("sim_start") or now)
    if live:
        end = now
    elif run.get("wall_seconds"):
        end = start + float(run["wall_seconds"])
    else:           # stopped before it could write its own record
        end = min(now, start + max(0.0, r.info.get("ended", time.time()) - r.info.get("started", time.time())))
    events = None if (not live and (run_dir / "events.json").exists()) else list(arm.events if arm else [])
    mdl = r.info.get("model") or {}
    run.update(status="running" if live else st.get("status") or run.get("status"),
               model_label=mdl.get("label") or run.get("model_label"))
    tl = TL.for_run_dir(run_dir, events=events, run=run, end=end, live=live)
    return {"ok": True, **tl, "uid": uid, "run_id": run["run_id"], "sim_start": start,
            "provider_id": mdl.get("provider"), "error_text": st.get("error_text")}


class _Videos:
    """Each finished run's video (playground/runvideo.py), one at a time, in its own low-priority
    process, then into the website's private storage with the run's other files."""

    def __init__(self):
        self.jobs: list = []
        self.cv = threading.Condition()
        self.working = False
        threading.Thread(target=self._loop, daemon=True, name="run-videos").start()

    def busy(self) -> bool:
        return self.working or bool(self.jobs)

    def add(self, sess, uid, entry, run_dir, cams, title):
        with self.cv:
            self.jobs.append((sess, uid, entry, pathlib.Path(run_dir), cams, title))
            self.cv.notify()

    def _loop(self):
        while True:
            with self.cv:
                while not self.jobs:
                    self.cv.wait()
                job = self.jobs.pop(0)
                self.working = True
            try:
                self._make(*job)
            except Exception as e:  # noqa: BLE001
                print("could not make a run's video:", e)
                job[2]["video"] = "failed"
            finally:
                self.working = False

    def _make(self, sess, uid, entry, run_dir, cams, title):
        if not (run_dir / "replay.npz").exists() or not (run_dir / "model.ref").exists():
            entry["video"] = "failed"
            return
        cmd = ["nice", "-n", "19", sys.executable, "-m", "playground.runvideo", str(run_dir), "--title", title[:300]]
        for cam, label in cams:
            cmd += ["--cam", f"{cam}={label}"]
        # Software OpenGL on a lab without a GPU: two of its threads, so the live sim keeps its share.
        env = dict(os.environ, LP_NUM_THREADS=os.environ.get("LP_NUM_THREADS", "2"))
        r = subprocess.run(cmd, cwd=str(HERE.parent), env=env, capture_output=True, text=True, timeout=3 * 3600)
        if r.returncode != 0 or not (run_dir / "video.mp4").exists():
            print("run video failed:", (r.stderr or r.stdout)[-600:])
            entry["video"] = "failed"
            return
        entry["video"] = "ready"
        if SAVE.blob_enabled() and sess.db_id:
            from . import runvideo as RV
            chunks, man = RV.parts(run_dir / "video.mp4")
            try:
                for i, c in enumerate(chunks):
                    SAVE._upload(entry["run_id"], f"video/part-{i:03d}", c, "application/octet-stream")
                SAVE._upload(entry["run_id"], "video/manifest.json", json.dumps(man).encode(), "application/json")
                entry["video_saved"] = True
            except Exception as e:  # noqa: BLE001
                print(f"run {entry['run_id']}: could not upload its video:", e)


VIDEOS_ON = os.environ.get("WETLAB_RUN_VIDEOS", "1") != "0"
VIDEOS = _Videos()


def _end_reason(status: str, limit, ai_done: bool, batch: dict | None) -> str:
    """Why a run ended, in plain words (the Results list and its squares)."""
    if status == "finished":
        return "The AI finished on its own" + (" and said DONE" if ai_done else ", without saying DONE")
    if status == "stopped":
        return "Stopped: you pressed Stop all" if batch and batch.get("cancelled") else "Stopped: you pressed Stop"
    if status == "time_limit":
        mins = f" ({float(limit) / 60:g} min)" if limit else ""
        return f"Cut off: it hit the time limit{mins}"
    return "Error: the AI could not keep going"


def _past_timeline(sess: "Session", uid: str, run_id: str) -> dict:
    """One of a robot's earlier runs (from its Results list), as _run_timeline shows a run."""
    from wetlabsim import timeline as TL
    h = next((x for x in sess.history.get(uid, []) if x.get("run_id") == run_id), None)
    if h is None or not re.match(r"^[\w.-]{1,120}$", run_id):
        return {"ok": False, "error": "no such run"}
    run_dir = sess.runs / run_id
    run = dict(h.get("run") or {})
    run.update(run_id=run_id, status=h.get("status"), model_label=h.get("model_label"))
    start = float(run.get("sim_start") or h.get("sim_start") or 0.0)
    end = start + float(h.get("seconds") or 0.0)
    events = None if (run_dir / "events.json").exists() else []
    tl = TL.for_run_dir(run_dir, events=events, run=run, end=end, live=False)
    return {"ok": True, **tl, "uid": uid, "run_id": run_id, "sim_start": start,
            "provider_id": h.get("provider"), "error_text": h.get("error_text")}


def _runs_page(runs: list[dict], runs_dir: pathlib.Path) -> str:
    """Every finished run, newest first, each opening the replay viewer (chat, files, rewind)."""
    import html
    rows = []
    for r in runs:
        try:
            res = json.loads((runs_dir / r["run_id"] / "result.json").read_text())
        except (OSError, ValueError):
            res = {}
        cost = res.get("cost_usd")
        when = r["run_id"][:8]
        when = f"{when[:4]}-{when[4:6]}-{when[6:8]} {r['run_id'][9:11]}:{r['run_id'][11:13]}"
        rows.append(
            f'<tr><td><a href="/viewer?run={html.escape(r["run_id"])}">{html.escape((r["task"] or "")[:140])}</a></td>'
            f'<td>{html.escape(str(r.get("model") or ""))}</td><td>{html.escape(str(r.get("status") or ""))}</td>'
            f'<td class="n">{r.get("wall_seconds") or "–"}</td><td class="n">{"–" if cost is None else f"${cost:.2f}"}</td>'
            f'<td class="n">{when} UTC</td></tr>')
    body = "".join(rows) or '<tr><td colspan="6" class="empty">No finished runs yet.</td></tr>'
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Past runs · MuJoCo Playground</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
<style>body{{margin:0;background:#F6F7F9;color:#1F2937;font:14px/1.5 Inter,system-ui,sans-serif}}
main{{max-width:1100px;margin:0 auto;padding:24px 16px}}h1{{font-size:20px;margin:0 0 4px;color:#111827}}
p{{margin:0 0 16px;color:#4B5563}}a{{color:#1D4ED8}}.wrap{{overflow-x:auto;background:#fff;border:1px solid #E5E7EB;border-radius:10px}}
table{{width:100%;border-collapse:collapse;font-size:13.5px}}th{{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#4B5563;padding:10px 12px;border-bottom:1px solid #E5E7EB}}
td{{padding:9px 12px;border-bottom:1px solid #EEF0F3;vertical-align:top}}td.n,th.n{{text-align:right;white-space:nowrap}}.empty{{color:#4B5563}}</style></head>
<body><main><h1>Past runs</h1><p><a href="/">← Back to the Playground</a> · Every run is public: open one to watch its replay, read the AI's chat and look at its files.</p>
<div class="wrap"><table><thead><tr><th>Task</th><th>Model</th><th>Result</th><th class="n">Seconds</th><th class="n">Cost</th><th class="n">Started</th></tr></thead>
<tbody>{body}</tbody></table></div></main></body></html>"""


# ------------------------------------------------------------------ sessions
# A session is one lab of its own: its own world (PlaygroundSim), stations, runs and chat. One
# server keeps several. Each belongs to the browser that made it (a random id the page keeps in
# localStorage, sent as X-Browser-Id; no sign-in): anyone can watch a session, only its owner
# can change it. On the public site a visitor's sessions all live in their own lab.
MAX_SESSIONS = 12           # worlds this server keeps at once (each is a full simulator)
SID_RE = re.compile(r"^[A-Za-z0-9_-]{4,40}$")


class Session:
    def __init__(self, sid: str, name: str, owner: str, sim: PlaygroundSim, base_url: str, runs: pathlib.Path):
        self.id, self.name, self.owner = sid, name, owner
        self.created = self.used = time.time()
        self.db_id: str | None = None          # its row in the website's database (signed-in owner)
        self.unsent: dict = {}                  # station -> {"task", "model"}: typed but not run yet
        self.share_token: str | None = None     # its share link is on (anyone with the link watches)
        # A copy of someone's shared robot (a robot share link): {"uid", "token", "from"}. Its scene
        # can't be changed; only that robot (and the copies a "Run task N times" makes) runs tasks.
        self.tryout: dict | None = None
        self.sim = sim
        self.base_url, self.runs = base_url, runs
        self.runner = Runner(f"{base_url}/s/{sid}", runs)      # Wet Lab: the scene's one robot
        self.board = self.runner.board
        self.runners: dict[str, Runner] = {}                     # free play: one per station
        self.history: dict[str, list] = {}       # free play: each station's finished runs, oldest first
        self.batches: dict[str, dict] = {}       # free play: each station's repeat runs (Run task N times)
        self.bench = LiberoScores(runs / "libero_results.jsonl")     # every LIBERO station's runs
        self.wetrobo = LiberoScores(runs / "wetrobo_results.jsonl", suites=False)  # every WetRobo station's runs
        self.wetbench = WL.WetBench(sim, self.runner, self, runs / "wetlab_results.jsonl")
        self.undo: list[dict] = []    # the scene before each of the user's own edits (sim.scene_state), newest last
        self.redo: list[dict] = []    # edits undone, to do again

    UNDO_MAX = 50

    def push_undo(self, state: dict):
        """Remember the scene from before one of the user's edits; a new edit forgets what was undone."""
        self.undo = (self.undo + [state])[-self.UNDO_MAX:]
        self.redo = []

    def forget_undo(self):
        """A robot ran (or the scene changed some other way): going back would undo its work too."""
        self.undo, self.redo = [], []

    def station_runner(self, uid: str) -> Runner:
        r = self.runners.get(uid)
        st = self.sim.station(uid)
        docs = "standard" if st is None or st.robot in ("franka", "aloha", "fr3_duo", "g1", "piper", "n220", "crx30ia", "rby1", "lite3", "m20") \
            or st.robot in _MA.ARMS else "assisted"
        if r is None or r.docs != docs and not r.active():
            r = self.runners[uid] = Runner(f"{self.base_url}/s/{self.id}/st/{uid}", self.runs, docs)
            r.on_done = lambda runner, uid=uid: self.run_ended(uid, runner)
        return r

    def run_ended(self, uid: str, runner: "Runner"):
        """A station's run has ended: into its Results list and the website's database, and
        the next run of its batch (the station put back as it was when the batch started)."""
        st = runner.status()
        run = dict(runner.board.run or {})
        mdl = runner.info.get("model") or {}
        b = self.batches.get(uid)
        status = st.get("status") or "error"
        entry = {"run_id": run.get("run_id") or "", "task": runner.info.get("task", "")[:4000],
                 "model": mdl.get("id"), "model_label": mdl.get("label"), "provider": mdl.get("provider"),
                 "status": status, "ok": status == "finished", "started": runner.info.get("started"),
                 "seconds": round(float(run.get("wall_seconds") or (runner.info.get("ended", time.time())
                                                                    - runner.info.get("started", time.time()))), 1),
                 "cost_usd": run.get("cost_usd"), "tokens": run.get("tokens"), "sim_start": run.get("sim_start"),
                 "error_text": st.get("error_text"),
                 "run": {k: run.get(k) for k in ("sim_start", "agent", "model", "model_label", "robot", "robot_label",
                                                 "gripper_label", "task", "time_limit", "cost_usd", "tokens",
                                                 "wall_seconds", "status") if k in run}}
        # Did the AI say it was done (its own word, DONE: see wetlabsim/run_agent.py)? And why the
        # run ended, in plain words, for the Results list.
        from wetlabsim.timeline import DONE_RE
        entry["ai_done"] = any(isinstance(x, dict) and x.get("kind") == "says"
                               and (DONE_RE.search(str(x.get("text", "")))
                                    or str(x.get("text", "")).startswith("Jev says the task is done"))
                               for x in list(runner.board.trace))
        entry["reason"] = _end_reason(status, runner.info.get("time_limit"), entry["ai_done"], b)
        lb = runner.info.get("libero")
        if lb:
            # LIBERO's own grade: passed if its goal held at any moment of the run
            t = LB.task(lb["task"])
            checks = lb.get("checks") or self.sim.libero_goal(uid) or [False] * len(t.goal)
            passed = bool(lb.get("passed")) or all(checks)
            if passed:
                status = "finished"
            entry.update(status=status, ok=passed,
                         libero={"task": t.id, "suite": t.suite, "index": t.index + 1, "setup": lb["setup"] + 1,
                                 "passed": passed, "checks": [{"text": g, "ok": bool(c)}
                                                              for g, c in zip(LB.goal_parts(t), checks)]})
            entry["reason"] = ("Passed: LIBERO's goal check held" if passed else
                               "Not passed: " + entry["reason"][0].lower() + entry["reason"][1:])
            if passed or status != "stopped":     # a run you stopped doesn't count
                self.bench.record({"task": t.id, "suite": t.suite, "language": t.language, "setup": lb["setup"] + 1,
                                   "model": entry["model"], "model_label": entry["model_label"] or entry["model"],
                                   "passed": passed, "how": entry["reason"], "seconds": lb.get("passed_at") or entry["seconds"],
                                   "cost_usd": entry["cost_usd"], "tokens": entry["tokens"], "run_id": entry["run_id"],
                                   "when": time.strftime("%Y-%m-%d %H:%M:%S")})
        wr = runner.info.get("wetrobo")
        if wr:
            # WetRobo: passed if its goal held at any moment of the run
            t = WR.task(wr["task"])
            checks = wr.get("checks") or self.sim.wetrobo_goal(uid) or [False] * len(t.goal)
            passed = bool(wr.get("passed")) or all(checks)
            if passed:
                status = "finished"
            entry.update(status=status, ok=passed,
                         wetrobo={"task": t.id, "title": t.title, "lab": wr["lab"], "lab_label": WR.LABS[wr["lab"]][1],
                                  "passed": passed, "checks": [{"text": g, "ok": bool(c)} for g, c in zip(t.goal, checks)]})
            entry["reason"] = ("Passed: the task's check held" if passed else
                               "Not passed: " + entry["reason"][0].lower() + entry["reason"][1:])
            if passed or status != "stopped":     # a run you stopped doesn't count
                self.wetrobo.record({"task": t.id, "lab": wr["lab"], "robot": wr.get("robot", "franka"), "model": entry["model"],
                                     "model_label": entry["model_label"] or entry["model"], "passed": passed,
                                     "how": entry["reason"], "seconds": wr.get("passed_at") or entry["seconds"],
                                     "cost_usd": entry["cost_usd"], "tokens": entry["tokens"], "run_id": entry["run_id"],
                                     "when": time.strftime("%Y-%m-%d %H:%M:%S")})
        self._note_changes(uid, runner, b)
        if b and not b.get("finished"):
            b["results"].append("succeeded" if entry["ok"] else "failed")
            idx = b.setdefault("running", {}).pop(uid, None)
            entry.update(batch=b["id"], index=idx or len(b["results"]), of=b["total"])
        if entry["run_id"]:
            self.history.setdefault(uid, []).append(entry)
            del self.history[uid][:-200]
        try:
            self.record_run(uid, runner)
        except Exception as e:  # noqa: BLE001
            print("could not record the run:", e)
        if entry["run_id"] and VIDEOS_ON:
            self.make_video(uid, entry)
        if b and not b.get("finished"):
            self._next_in_batch(uid, b)

    def _note_changes(self, uid: str, runner: "Runner", b: dict | None):
        """A run has ended: which objects in the lab it moved (anywhere, not only on its own
        table), so its robot's Reset can put them back. An object that stood on the table of
        another robot working at the same time is left to that robot."""
        ended = self.__dict__.setdefault("ended_at", {})
        started = float(runner.info.get("started") or 0.0)
        try:
            if not b or not b.get("scene0"):
                return
            others = {v for v, r in self.runners.items() if v != uid and (r.active() or ended.get(v, 0.0) > started)}
            moved = {o for o, at in self.sim.scene_changes(b["scene0"]).items() if at not in others}
            token = f"{b['id']}:{uid}"
            for o in moved:
                self.sim.touched[o] = token
            b.setdefault("changed", {}).setdefault(uid, set()).update(moved)
        except Exception as e:  # noqa: BLE001     never let this stop the run being recorded
            print("could not note what the run moved:", e)
        finally:
            ended[uid] = time.time()

    def make_video(self, uid: str, entry: dict) -> bool:
        """Queue a run's video (its robot's scene, overhead and wrist cameras). False when it can't
        be made: the robot is gone, or the run didn't save its replay."""
        arm, st_ = self.sim.arms.get(uid), self.sim.station(uid)
        run_dir = self.runs / entry["run_id"]
        if arm is None or not ((run_dir / "replay.npz").exists() and (run_dir / "model.ref").exists()):
            return False
        entry["video"] = "making"
        cams = [("side", "Scene"), ("overhead", "Overhead camera")] + \
            [(k, k.replace("_", " ").capitalize() + " camera") for k in arm.P["cameras"] if "wrist" in k]
        VIDEOS.add(self, uid, entry, run_dir,
                   [(arm.P["cameras"][k], lab) for k, lab in cams if k in arm.P["cameras"]],
                   " · ".join(x for x in ((st_.name if st_ else uid), entry.get("model_label") or "",
                                          " ".join((entry.get("task") or "").split())) if x))
        return True

    def _next_in_batch(self, uid: str, b: dict):
        """This station's run of a batch has ended: its next run (if the batch has runs left
        that no other station has taken), from the station as it was when the batch started.
        The batch is finished once none of its stations has a run going."""
        b.setdefault("running", {}).pop(uid, None)
        snap = (b.get("snaps") or {}).get(uid) or (b["snap"] if uid == b.get("home", uid) else None)
        st_ = self.sim.station(uid)
        if b.get("started", len(b["results"])) >= b["total"] or b.get("stop_after") or b.get("cancelled"):
            pass
        elif st_ is not None and st_.libero and not st_.free:      # its next layout is laid out as its run starts
            self._queue_batch_run(uid, b)
        elif snap is None or st_ is None or not self.sim.restore_station(snap):
            b["note"] = "the lab changed, so the remaining runs were not started"
            b["cancelled"] = True
        else:
            self._queue_batch_run(uid, b)
        if not b["running"]:
            b["finished"] = True

    def _queue_batch_run(self, uid: str, b: dict):
        b["started"] = b.get("started", 0) + 1
        b.setdefault("running", {})[uid] = b["started"]
        job = {"session": self.id, "station": uid, "task": b["task"], "model": b["model"],
               "limit": b["limit"], "queued": time.time()}
        if "setup0" in b:            # a LIBERO station: this run's official starting layout
            job["setup"] = (b["setup0"] + b["started"] - 1) % b["setups"]
        with QUEUE_LOCK:
            QUEUE.append(job)
        _start_queued()

    def drop_batch(self, b: dict):
        """Stop a batch: its waiting runs never start; the ones going are stopped."""
        b["cancelled"] = True
        mine = set(b.get("stations") or [])
        with QUEUE_LOCK:
            gone = [q["station"] for q in QUEUE if q["session"] == self.id and q["station"] in mine]
            QUEUE[:] = [q for q in QUEUE if not (q["session"] == self.id and q["station"] in mine)]
        for u in gone:
            b.setdefault("running", {}).pop(u, None)
        for u in mine:
            r = self.runners.get(u)
            if r and r.active():
                r.stop()
            else:
                b.setdefault("running", {}).pop(u, None)
        if not b.get("running"):
            b["finished"] = True

    def batch_history(self, uid: str) -> list[tuple[str, dict]]:
        """A robot's Results list, oldest first, with the runs its batches' copies did too
        (Run task N times side by side): (station uid, entry) pairs."""
        own = self.history.get(uid, [])
        ids = {e.get("batch") for e in own if e.get("batch")}
        b = self.batches.get(uid)
        if b:
            ids.add(b["id"])
        out = [(uid, e) for e in own]
        for u, h in self.history.items():
            if u != uid:
                out += [(u, e) for e in h if e.get("batch") in ids]
        # a batch's runs together, in run order, where its first run started
        first = {}
        for _, e in out:
            k = e.get("batch") or e.get("run_id")
            first[k] = min(first.get(k, 1e18), e.get("started") or 0)
        out.sort(key=lambda ue: (first[ue[1].get("batch") or ue[1].get("run_id")], ue[1].get("batch") or "",
                                 ue[1].get("index") or 0, ue[1].get("started") or 0))
        return out

    def batch_status(self, uid: str) -> dict | None:
        b = self.batches.get(uid)
        if not b:
            return None
        return {"id": b["id"], "total": b["total"], "results": list(b["results"]),
                "finished": bool(b.get("finished")), "stop_after": bool(b.get("stop_after")),
                "note": b.get("note", ""), "running": len(b.get("running") or {}),
                "stations": list(b.get("stations") or [uid]), "copies": [u for u in b.get("copies") or []
                                                                         if self.sim.station(u) is not None],
                "home": b.get("home", uid), "index": (b.get("running") or {}).get(uid)}

    def record_run(self, uid: str, runner: "Runner"):
        """A finished run, into the website's database: its runs row (which robot, starter kit,
        model, task, outcome, cost) and a run_files row per file the agent wrote or changed."""
        if not (SAVE.enabled() and self.db_id):
            return
        run_id = runner.board.run.get("run_id")
        if not run_id:
            return
        run_dir = runner.runs / run_id
        def read(name):
            try:
                return json.loads((run_dir / name).read_text())
            except (OSError, ValueError):
                return {}
        start, result, st, mdl = read("workspace_start.json"), read("result.json"), runner.status(), runner.info.get("model") or {}
        station = self.sim.station(uid)
        files = SAVE.ai_files(run_dir)
        folder = SAVE.upload_run(run_dir, run_id, files)      # into private Blob, through the website
        SAVE.record_run({"run_id": run_id, "session_id": self.db_id, "robot_station_id": uid,
                         "robot_type": start.get("robot_type") or (station.robot if station else None),
                         "robot_kit_version": start.get("robot_kit_version"), "started_by_user_id": SAVE.OWNER_USER,
                         "ai_provider": mdl.get("agent"), "ai_model": mdl.get("model") or mdl.get("id"),
                         "task_prompt": runner.info.get("task"), "run_outcome": st.get("status"),
                         "started_at": runner.info.get("started"), "ended_at": time.time(),
                         "cost_usd": result.get("cost_usd"), "blob_folder_path": folder})
        SAVE.record_files(run_id, files)

    def active(self) -> bool:
        return (self.runner.active() or self.wetbench.active()
                or any(r.active() for r in self.runners.values())
                or any(q["session"] == self.id for q in QUEUE))

    def status(self) -> str:
        """working (an AI is running), finished (a run has ended) or empty (nothing run yet)."""
        if self.active():
            return "working"
        if self.runner.info or any(r.info for r in self.runners.values()):
            return "finished"
        return "empty"

    def summary(self) -> dict:
        n = len(self.sim.stations) if self.sim.scene_mode == "free" else 1
        task = next((r.info.get("task", "") for r in self.runners.values() if r.active()), "") or \
            (self.runner.info.get("task", "") if self.runner.active() else "")
        return {"id": self.id, "name": self.name, "stations": n, "used": self.used, "created": self.created,
                "status": self.status(), "mode": self.sim.scene_mode, "task": task[:200], "shared": bool(self.share_token)}

    def layout(self) -> dict:
        """The lab as built (stations and objects where they are now), for "Copy to my sessions"."""
        s = self.sim
        with s.lock:
            if s.scene_mode == "free":
                s._sync_placed()
            return {"name": self.name,
                    "stations": [{"uid": st.uid, "robot": st.robot, "pos": list(st.pos), "yaw": st.yaw, "name": st.name,
                                  "kind": st.kind, **({"task": st.task, "setup": st.setup, "free": st.free} if st.libero or st.wetrobo else {}),
                                  **({"open": True} if st.open_cell else {}),
                                  **({"mount": st.as_dict()["mount"]} if st.moved else {})}
                                 for st in s.stations],
                    "objects": [{"uid": o.uid, "item": o.item, "pos": list(o.pos), "yaw": o.yaw,
                                 "quat": list(o.quat) if o.quat is not None else None,
                                 **({"speed": o.speed} if o.speed is not None else {})} for o in s.placed],
                    "paused": bool(s.paused), "settings": ST.jsonable(s.settings),
                    # AI-made objects (aimade.py) travel with the session; so do the photos they came from
                    **({"ai_items": AI.export({o.item for o in s.placed if AI.is_ai(o.item)})}
                       if any(AI.is_ai(o.item) for o in s.placed) else {}),
                    **({"photos": [{k: v for k, v in r.items()} for r in self.photos[-50:]]}
                       if getattr(self, "photos", None) else {}),
                    **({"tryout": dict(self.tryout)} if self.tryout else {})}

    def tryout_robots(self) -> set:
        """A shared robot's copy: the stations that may be picked and run (the robot, and its
        "Run task N times" copies)."""
        if not self.tryout:
            return set()
        uid = self.tryout["uid"]
        return {uid} | {u for u, bt in self.batches.items() if bt.get("home") == uid}

    def stop(self):
        for b in self.batches.values():
            b["cancelled"] = True
            b["running"] = {u: i for u, i in (b.get("running") or {}).items()
                            if self.runners.get(u) and self.runners[u].active()}
            if not b["running"]:
                b["finished"] = True
        with QUEUE_LOCK:
            QUEUE[:] = [q for q in QUEUE if q["session"] != self.id]
        self.wetbench.stop()
        self.runner.stop()
        for r in self.runners.values():
            r.stop()


SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = threading.Lock()
ACCOUNT_OWNER = "account-owner"     # a signed-in account's lab: its owner, on any browser
SAVED_AT_START = 4                  # saved sessions a lab opens with; older ones open on request
_OLDER = {"t": 0.0, "rows": []}     # the saved sessions list, read from the database at most every 20 s
# A saved session that isn't open here but was saved this recently is still open somewhere else
# (a tab left on the lab of an older build, say): opening it here too would make two live copies
# that save over each other, so it waits until that one has closed.
OPEN_ELSEWHERE_S = 120


def _saved_recently(row: dict) -> bool:
    return time.time() - (row.get("saved") or 0) < OPEN_ELSEWHERE_S


def _older_sessions(open_ids: set) -> list[dict]:
    """The owner's saved sessions that aren't open in this lab (the sidebar's "Older sessions")."""
    if not SAVE.enabled():
        return []
    if time.time() - _OLDER["t"] > 20:
        try:
            _OLDER["rows"] = SAVE.list_sessions(50)
        except Exception as e:  # noqa: BLE001
            print("could not list saved sessions:", e)
        _OLDER["t"] = time.time()
    return [{"db": r["session_id"], "name": r["session_name"], "saved": r.get("saved") or 0}
            for r in _OLDER["rows"] if r["session_id"] not in open_ids and r["session_id"] not in _LOADING
            and not _saved_recently(r)]


def _snapshot(sess: Session):
    """What autosave keeps of a session: (db id, name, layout, unsent tasks)."""
    layout = sess.layout()
    layout.pop("name", None)
    # The Results lists (the session's own, so not in layout(): anyone watching may copy that).
    layout["history"] = {uid: [{k: v for k, v in e.items() if k != "run"} for e in h[-100:]]
                         for uid, h in sess.history.items()}
    return sess.db_id, sess.name, layout, sess.unsent


def open_saved(db_id: str) -> Session | None:
    """A saved session of the owner's, open in this lab (loaded from the database if needed)."""
    ev = _LOADING.get(db_id)
    if ev is not None:          # still being built at the lab's start: wait for that one
        ev.wait(120)
    for x in list(SESSIONS.values()):
        if x is not None and x.db_id == db_id:
            return x
    row = SAVE.load_session(db_id)
    return _from_row(row) if row else None


def _tryout_of(layout: dict) -> dict | None:
    """A saved copy of a shared robot: which robot, from which link, shared by whom."""
    t = layout.get("tryout") if isinstance(layout, dict) else None
    if not (isinstance(t, dict) and re.match(r"^st\d{1,3}$", str(t.get("uid", "")))):
        return None
    return {"uid": str(t["uid"]), "token": str(t.get("token", ""))[:64], "from": str(t.get("from", ""))[:60]}


# Robot share links made here without a website (local runs): token -> the share, as the
# website's database keeps it (savestore.load_robot_share).
LOCAL_SHARES: dict[str, dict] = {}


def share_robot(sess: Session, uid: str) -> str:
    """A link to one robot of this session: the scene as it is now, that robot, its typed task.
    Answers the link's token."""
    st = sess.sim.station(uid)
    if st is None:
        raise RobotError("no such robot")
    layout = sess.layout()
    layout.pop("tryout", None)
    tok = secrets.token_urlsafe(16)
    unsent = {k: v for k, v in (sess.unsent.get(uid) or {}).items() if k == "task"}
    if SAVE.enabled():
        SAVE.save_robot_share(tok, sess.db_id, uid, st.name or "", layout, unsent)
    else:
        LOCAL_SHARES[tok] = {"share_token": tok, "station_id": uid, "robot_name": st.name or "",
                             "scene_layout": layout, "unsent_task": unsent, "owner_name": ""}
    return tok


def open_robot_share(token: str, owner: str) -> Session | None:
    """Someone's shared robot, opened for this browser (or account): their own copy of the scene,
    locked, focused on that robot. Opening the same link again comes back to the same copy."""
    for x in list(SESSIONS.values()):
        if x is not None and x.owner == owner and x.tryout and x.tryout.get("token") == token:
            return x
    if not re.match(r"^[\w-]{10,64}$", token):
        return None
    row = SAVE.load_robot_share(token) if SAVE.enabled() else LOCAL_SHARES.get(token)
    if not row or not (row.get("scene_layout") or {}).get("stations"):
        return None
    uid = row["station_id"]
    db_id = None
    if SAVE.enabled():
        import uuid
        db_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"robot-share:{token}:{SAVE.OWNER_USER}"))
        if SAVE.load_session(db_id):           # their copy from before: as they left it
            return open_saved(db_id)
    who = (row.get("owner_name") or "").strip().split(" ")[0]
    name = f"{row.get('robot_name') or 'Robot'} · shared" + (f" by {who}" if who else "")
    sess = new_session(owner, name[:60], layout=row["scene_layout"], db_id=db_id)
    sess.tryout = {"uid": uid, "token": token, "from": who}
    task = (row.get("unsent_task") or {}).get("task")
    if task:
        sess.unsent = {uid: {"task": str(task)[:8000], "model": ""}}
    if sess.sim.station(uid) is not None:
        sess.sim.active_station = uid
        sess.sim.frame_station(uid, glide=False)
    return sess


def _view_ok(v) -> bool:
    """A saved main-view camera (a photo scene's view from the photo's camera) that can be used."""
    try:
        return (len(v["lookat"]) == 3 and all(math.isfinite(float(x)) for x in v["lookat"])
                and 0.1 < float(v["distance"]) < 100 and math.isfinite(float(v["azimuth"]))
                and -90 <= float(v["elevation"]) <= 90)
    except (TypeError, KeyError, ValueError):
        return False


def _from_row(row: dict) -> Session:
    sess = new_session(ACCOUNT_OWNER, row["session_name"], layout=row["scene_layout"] or {}, db_id=row["session_id"])
    sess.unsent = row["unsent_tasks"] or {}
    sess.share_token = row.get("share_token")
    sess.tryout = _tryout_of(row["scene_layout"] or {})
    hist = (row["scene_layout"] or {}).get("history")
    if isinstance(hist, dict):
        sess.history = {str(k): [e for e in v if isinstance(e, dict)] for k, v in hist.items()
                        if re.match(r"^st\d{1,3}$", str(k)) and isinstance(v, list)}
        for h in sess.history.values():
            for e in h:
                if e.get("video") == "making":      # the lab closed before it was made
                    e["video"] = "failed"
    if AUTOSAVE:
        AUTOSAVE.seed(*_snapshot(sess))
    return sess


# Saved sessions still being built at the lab's start (db id -> set once it is open here): the
# newest opens before the lab answers, the rest right after, so the page needn't wait for them.
_LOADING: dict[str, threading.Event] = {}


def _build_saved(row: dict, n: int) -> Session | None:
    t = time.time()
    try:
        sess = _from_row(row)
    except Exception as e:  # noqa: BLE001
        print("could not load a saved session:", e)
        return None
    print(f"startup: session {n} built in {time.time() - t:.1f} s ({len(sess.sim.stations)} stations, "
          f"{len(sess.sim.placed)} objects)", flush=True)
    return sess


def _load_saved() -> int:
    """At start: the owner's most recently saved sessions, and autosave from then on. The newest
    is built now; the others in the background (the lab answers meanwhile; the sidebar shows them
    as they open). Autosave starts once they are all open."""
    global AUTOSAVE
    AUTOSAVE = SAVE.Autosaver(lambda: [x for x in list(SESSIONS.values()) if x is not None and x.db_id
                                       and x.owner == ACCOUNT_OWNER and x.sim.scene_mode == "free"], _snapshot)
    try:
        rows = SAVE.load_sessions(SAVED_AT_START)
    except Exception as e:  # noqa: BLE001
        print("could not load saved sessions:", e)
        rows = []
    startup_log(f"{len(rows)} saved sessions read from the database")
    if not rows:
        AUTOSAVE.start()
        return 0
    rest = rows[1:]
    for r in rest:
        _LOADING[r["session_id"]] = threading.Event()
    first = _build_saved(rows[0], 1)

    def load_rest():
        for i, r in enumerate(rest):
            sess = _build_saved(r, i + 2)
            if sess is not None and first is not None:
                sess.used = sess.created = first.used - 1 - i     # listed under the newest, in saved order
            _LOADING.pop(r["session_id"]).set()
        startup_log("all saved sessions open")
        AUTOSAVE.start()
    if rest:
        threading.Thread(target=load_rest, daemon=True, name="load-saved").start()
    else:
        AUTOSAVE.start()
    return 1 if first is not None else (len(rest) or 0)


AUTOSAVE = None


def _world_from_layout(layout: dict | None):
    """Stations and objects from a layout (checked: known robots and objects only)."""
    from wetlabsim import scene as WS

    from . import world as W
    if not layout:
        return [], []
    stations, placed = [], []
    for st in (layout.get("stations") or [])[:12]:
        if st.get("robot") not in WS.ROBOTS or not re.match(r"^st\d{1,3}$", str(st.get("uid", ""))):
            continue
        if any(x.uid == st["uid"] for x in stations):
            continue
        kind = st.get("kind") if st.get("kind") in W.KINDS else "table"
        task, setup = "", 0
        free = bool(st.get("free")) and (kind == "libero" or bool(WR.lab_of(kind)))
        if kind == "libero":
            from . import libero as LB
            try:
                t = LB.task(str(st.get("task", "")))
            except KeyError:
                continue
            task, setup = t.id, int(st.get("setup", 0)) % t.n_setups
        if WR.lab_of(kind) and not free:
            if str(st.get("task", "")) not in WR.TASKS:
                continue
            task = str(st["task"])
        stations.append(W.Station(st["uid"], "franka" if kind == "libero" or WR.lab_of(kind) and st["robot"] not in WR.ROBOTS else st["robot"],
                                  (float(st["pos"][0]), float(st["pos"][1])),
                                  float(st.get("yaw", 0.0)), str(st.get("name") or "")[:40], kind, task, setup, free,
                                  bool(st.get("open"))))
        if kind == "bare":                # what a robot with no table stands on
            try:
                stations[-1].ground = min(max(float(st.get("ground") or 0.0), 0.0), W.ROBOT_Z_MAX)
            except (TypeError, ValueError):
                pass
        mt = st.get("mount")
        if isinstance(mt, dict) and not stations[-1].fixed_why():   # its robot where the user put it
            try:
                at = mt.get("at")
                stations[-1].robot_at = (float(at[0]), float(at[1])) if at else None
                stations[-1].robot_turn = float(mt.get("turn") or 0.0)
                stations[-1].robot_z = (min(max(float(mt["z"]), 0.0), W.ROBOT_Z_MAX)
                                        if mt.get("z") is not None else None)
            except (TypeError, ValueError, IndexError):
                pass
    known = {i["id"] for i in catalog.available()} | set(AI.load(layout.get("ai_items")))
    for o in (layout.get("objects") or [])[:200]:
        if o.get("item") not in known or not re.match(r"^[\w.-]{1,80}$", str(o.get("uid", ""))):
            continue
        q = o.get("quat")
        sp = o.get("speed")
        placed.append(W.Placed(o["uid"], o["item"], tuple(float(v) for v in o["pos"][:3]), float(o.get("yaw", 0.0)),
                               tuple(float(v) for v in q[:4]) if q else None,
                               speed=CV.clamp(sp) if isinstance(sp, (int, float)) and CV.is_conveyor(o["item"]) else None))
    return stations, placed


def new_session(owner: str, name: str | None = None, layout: dict | None = None, default: bool = False,
                db_id: str | None = None) -> Session:
    """A new session for this browser: blank (no stations), the starter lab (default: one Franka),
    or a copy of a layout. Named "Untitled lab", "Untitled lab 2", ... unless named."""
    with SESSIONS_LOCK:
        if len(SESSIONS) >= MAX_SESSIONS:
            raise RobotError(f"this server holds {MAX_SESSIONS} sessions at most; none can be added now")
        mine = {x.name for x in SESSIONS.values() if x is not None and x.owner == owner}   # (None: one still loading)
        if not name:
            name, n = "Untitled lab", 1
            while name in mine:
                n += 1
                name = f"Untitled lab {n}"
        sid = secrets.token_urlsafe(6).replace("_", "x").replace("-", "y")
        SESSIONS[sid] = None      # reserved while its world loads
    try:
        if default:
            sim = PlaygroundSim()
        else:
            stations, placed = _world_from_layout(layout)
            try:
                cfg = ST.clean((layout or {}).get("settings"))
            except ValueError as e:
                print("ignoring a saved session's settings:", e)
                cfg = {}
            sim = PlaygroundSim(placed=placed, stations=stations, settings=cfg)
            nums = [int(m.group(1)) for o in placed for m in [re.search(r"_(\d+)$", o.uid)] if m]
            sim._uid = max(nums, default=0)
        log_root = pathlib.Path(os.environ.get("WETLAB_SESSION_DIR") or PGHandler.runs_dir)
        sim.open_log(log_root / time.strftime(f"session-%Y%m%d-%H%M%S-{sid}"))
        if layout and layout.get("paused"):
            sim.pause()                    # the world comes back the way it was left
        sim.start()
        view = next((r["view"] for r in reversed((layout or {}).get("photos") or [])
                     if isinstance(r, dict) and _view_ok(r.get("view"))), None)
        if view:                           # a scene from a photo: looking in from where the photo was taken
            sim._set_view(view, False)
        else:
            sim.frame_lab(glide=False)
    except Exception:
        with SESSIONS_LOCK:
            SESSIONS.pop(sid, None)
        raise
    sess = Session(sid, name[:60], owner, sim, PGHandler.base_url, PGHandler.runs_dir)
    sess.photos = [{k: r.get(k) for k in ("id", "made", "file", "blob", "build", "view")}  # scenes made from photos
                   for r in ((layout or {}).get("photos") or [])[-50:] if isinstance(r, dict)]
    if SAVE.enabled():
        import uuid
        sess.db_id = db_id or str(uuid.uuid4())
    with SESSIONS_LOCK:
        SESSIONS[sid] = sess
    return sess


def _warm_loop():
    """Every session's 3D data (scene3d: hashes, meshes, textures) made ready in the background
    as soon as its world is built or rebuilt, so the page can switch to it without waiting."""
    done: dict[int, object] = {}
    while True:
        now = {}
        for x in [x for x in list(SESSIONS.values()) if x is not None]:
            m = x.sim.m
            if done.get(id(x)) is not m:
                try:
                    S3.warm(m)
                except Exception as e:  # noqa: BLE001
                    print("could not prepare a session's 3D view:", e)
            now[id(x)] = m
        done = now
        time.sleep(0.5)


def get_session(sid: str | None) -> Session | None:
    return SESSIONS.get(sid) if sid else None


def first_session() -> Session | None:
    """The oldest session: what a request that names none (an old link, a tool) talks to."""
    live = [x for x in SESSIONS.values() if x is not None]
    return min(live, key=lambda x: x.created) if live else None


def _mat_base(cls: str) -> dict:
    """A material class's own contact numbers in the Playground (before a session's changes)."""
    from wetlabsim import scene as WS

    from . import world as W
    return {"prop": W.PROP, "furniture": W.FURNITURE}.get(cls) or WS.MATERIALS[cls]


_LAB_DEFAULTS = None            # the Playground's own settings (an empty lab), for the settings panel
QUEUE: list[dict] = []          # free-play runs waiting for a free slot, oldest first
QUEUE_LOCK = threading.Lock()


def _queue_position(sid, uid):
    for i, q in enumerate(QUEUE):
        if q["session"] == sid and q["station"] == uid:
            return i + 1
    return None


def _keep_replay(sess: Session, uid: str, r: Runner):
    """A run that is about to be stopped for passing keeps its replay, so it still gets a video:
    the runner saves the replay when a run ends on its own, and stopping the AI stops it too."""
    run_id, arm = (r.board.run or {}).get("run_id"), sess.sim.arms.get(uid)
    if not run_id or arm is None or not (r.runs / run_id).is_dir():
        return
    try:
        sess.sim.save_recording(r.runs / run_id / "replay.npz", since=arm.recording_from)
    except Exception as e:  # noqa: BLE001
        print("could not keep the passed run's replay:", e)


def _watch_bench(sess: Session, uid: str, r: Runner, key: str, goal):
    """A benchmark station's run (r.info[key]): it passes the moment its goal holds, and the AI
    is then stopped."""
    info = r.info
    while r.active() and r.info is info:
        each = goal(uid)
        if each is None:
            return
        if all(each):
            info[key]["passed"] = True
            info[key]["checks"] = each
            info[key]["passed_at"] = round(time.time() - info["started"], 1)
            time.sleep(1.0)               # its last messages arrive first
            _keep_replay(sess, uid, r)
            r.stop()
            return
        time.sleep(0.1)


def _watch_libero(sess: Session, uid: str, r: Runner):
    """A LIBERO station's run: it passes the moment LIBERO's goal holds (LIBERO ends an episode on
    success), and the AI is then stopped."""
    info = r.info
    while r.active() and r.info is info:
        each = sess.sim.libero_goal(uid)
        if each is None:
            return
        if all(each):
            info["libero"]["passed"] = True
            info["libero"]["checks"] = each
            info["libero"]["passed_at"] = round(time.time() - info["started"], 1)
            time.sleep(1.0)               # its last messages arrive first
            _keep_replay(sess, uid, r)
            r.stop()
            return
        time.sleep(0.1)


def _all_runners():
    return [r for x in list(SESSIONS.values()) if x is not None for r in list(x.runners.values())]


def _building() -> bool:
    """A scene being built in any session counts as use, so the container doesn't close under it."""
    return any(getattr(getattr(x, "scenegen", None), "active", lambda: False)()
               or getattr(getattr(x, "scenegen", None), "polishing", False)      # a photo's scene, polished
               for x in list(SESSIONS.values()) if x is not None)


def _scene_building(cur) -> bool:
    """A scene is being built (so another can't start). A photo's scene still being polished in
    the background stops polishing instead: what it has put in so far stays."""
    if cur is None:
        return False
    if cur.status()["active"]:
        return True
    if getattr(cur, "polishing", False):
        cur.stop = True
    return False


def _start_queued():
    """Start waiting runs while there is room (MAX_ACTIVE on the public site; no limit locally)."""
    with QUEUE_LOCK:
        while QUEUE:
            # Runs at once on this server: on the public site that is one account's Modal container,
            # so the limit is per account.
            active = sum(1 for r in _all_runners() if r.active())
            if PUBLIC and active >= MAX_ACTIVE:
                return
            job = QUEUE.pop(0)
            sess = get_session(job["session"])
            st = sess.sim.station(job["station"]) if sess else None
            if st is None:
                continue
            slot = None
            try:
                r = sess.station_runner(job["station"])
                r.slot = slot
                if st.libero and not st.free:
                    # LIBERO: the run's official starting layout, LIBERO's site sheet, and its goal
                    # check watched while the run goes
                    sess.sim.libero_layout(st.uid, job.get("setup", st.setup))
                    r.start(job["task"], job["model"], sess.sim.libero_sheet(st.uid), job["limit"])
                    r.info["libero"] = {"task": st.task, "setup": job.get("setup", st.setup)}
                    threading.Thread(target=_watch_libero, args=(sess, st.uid, r), daemon=True).start()
                else:
                    # (a free LIBERO room: the room's own site sheet, your task, no goal check)
                    r.start(job["task"], job["model"], sess.sim.libero_sheet(st.uid) if st.libero else
                            site.site_sheet(sess.sim.placed, st, sess.sim.stations), job["limit"])
                    if st.wetrobo and st.task:      # WetRobo: its goal check watched while the run goes
                        r.info["wetrobo"] = {"task": st.task, "lab": st.wetrobo, "robot": st.robot}
                        threading.Thread(target=_watch_bench, args=(sess, st.uid, r, "wetrobo",
                                                                    sess.sim.wetrobo_goal), daemon=True).start()
            except Exception as e:  # noqa: BLE001
                LABS.free_slot(slot)
                print("could not start a queued run:", e)


_GZIP_TYPES = ("application/json", "text/html", "text/plain", "text/css", "text/javascript", "application/javascript",
               "image/svg+xml")


class PGHandler(Handler):
    def _send(self, code, body: bytes, ctype="application/json", headers=None):
        """Every reply; text over a few KB goes gzipped when the browser takes it (the page and the
        object catalog are a few hundred KB each, and a new container's address is never cached)."""
        headers = dict(headers or {})
        if (len(body) > 4096 and "Content-Encoding" not in headers and ctype.split(";")[0].strip() in _GZIP_TYPES
                and "gzip" in (self.headers.get("Accept-Encoding") or "")):
            import gzip
            body, headers["Content-Encoding"] = gzip.compress(body, 4), "gzip"
            headers.setdefault("Vary", "Accept-Encoding")
        return super()._send(code, body, ctype, headers)

    # Set for each request from its session (_bind_session): that session's world, runs and chat.
    sess: Session
    sim: PlaygroundSim
    runner: Runner              # the scene's one robot (LIBERO, Wet Lab, and the robot cell's own URLs)
    runners: dict               # free play: one per station, by station id
    bench: LiberoScores
    wetbench: WL.WetBench
    base_url = ""

    def _account_info(self, fresh: bool = False) -> dict:
        """General settings (the owner's own): time limit and which companies are connected."""
        try:
            st = ACCT.settings(fresh=fresh)
        except RuntimeError as e:
            return {"ok": False, "error": f"Couldn't load your settings: {e}"}
        return {"ok": True, "run_minutes": st["run_minutes"], "min_minutes": ACCT.MIN_MINUTES,
                "max_minutes": ACCT.MAX_MINUTES, "required": PUBLIC,
                "providers": [{"id": k, "label": v["label"], **({"connected": True, **st["connections"][k]}
                                                                if k in st["connections"] else {"connected": False})}
                              for k, v in ACCT.PROVIDERS.items()]}

    def _account_change(self):
        """POST /pg/account {action: minutes|connect|disconnect, ...}: saved at once (no Save button)."""
        b = self._body()
        act = b.get("action")
        try:
            if act == "minutes":
                ACCT.set_minutes(b.get("minutes"))
            elif act == "connect":
                if b.get("provider") not in ACCT.PROVIDERS:
                    return self._json({"ok": False, "error": "unknown company"})
                err = ACCT.connect(b["provider"], str(b.get("key") or "")[:400])
                if err:
                    return self._json({"ok": False, "error": err, "provider": b["provider"]})
            elif act == "disconnect":
                ACCT.disconnect(b.get("provider"))
            elif act in ("chatgpt_start", "chatgpt_status", "chatgpt_cancel"):
                return self._chatgpt_login(act)
            else:
                return self._json({"ok": False, "error": "unknown action"})
        except (ValueError, RuntimeError) as e:
            return self._json({"ok": False, "error": str(e)})
        return self._json(self._account_info())

    def _chatgpt_login(self, act: str):
        """Sign in with ChatGPT (OpenAI, for Codex runs): start Codex's device code sign-in, then
        poll it until the person has approved the code on OpenAI's page; the login is then saved
        as the OpenAI connection (playground/chatgpt_login.py)."""
        from . import chatgpt_login as CL
        if act == "chatgpt_cancel":
            CL.cancel()
            return self._json({"ok": True})
        if act == "chatgpt_start":
            if isinstance(ACCT.store(), ACCT.NoStore):
                return self._json({"ok": False, "error": "sign in on the website to change your settings"})
            CL.start(RUN_LAUNCHER)
        login = CL.current()
        if login is None:
            return self._json({"ok": False, "error": "No ChatGPT sign-in is going. Start again."})
        st = login.status()
        if st["state"] == "done":
            CL.cancel()
            err = ACCT.connect_chatgpt(login.login)
            if err:
                return self._json({"ok": False, "error": err, "provider": "openai"})
            return self._json({**self._account_info(), "chatgpt": {"state": "done"}})
        if st["state"] in ("failed", "cancelled"):
            return self._json({"ok": False, "error": st.get("error") or "Sign-in cancelled.", "provider": "openai"})
        return self._json({"ok": True, "chatgpt": st})

    def _bind_session(self) -> bool:
        """Which session this request is for: /s/<id>/... (the robot API and the page's links),
        else ?s=<id> or X-Session, else the oldest one. False (and an error sent) if it names
        one that doesn't exist."""
        sid = None
        if self.path.startswith("/s/"):
            _, _, sid, rest = (self.path.split("/", 3) + [""])[:4]
            self.path = "/" + rest
        else:
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            sid = (q.get("s") or [None])[0] or self.headers.get("X-Session") or None
        # A request naming no session (the catalog, logos, thumbnails) goes to the oldest one,
        # except for a share-link viewer: theirs is the session they may watch (the owner's
        # oldest one is private, so the page would never finish loading).
        sess = get_session(sid) if sid else (self._watching() or first_session())
        if sess is None:
            if sid:
                self._err("no such session (it may have closed)", 404)
            else:
                self._err("no session yet", 503)
            return False
        if self._private() and self._watching() is not sess:
            self._err("this lab is private", 403)
            return False
        self.sess = sess
        self.sim, self.runner, self.runners = sess.sim, sess.runner, sess.runners
        self.bench, self.wetbench, self.board = sess.bench, sess.wetbench, sess.board
        return True

    def _browser(self) -> str:
        # A lab owned by a signed-in account: its owner is the same person on any browser.
        if LABS.OWNER_USER and LABS.OWNER_KEY and LABS.owner_ok(self.headers):
            return ACCOUNT_OWNER
        b = self.headers.get("X-Browser-Id", "")
        return b if re.match(r"^[A-Za-z0-9_-]{8,64}$", b) else ""

    def _owns(self) -> bool:
        """Whether this request may change its session: the lab's owner key (public site), and
        the session's own browser."""
        if not LABS.owner_ok(self.headers):
            return False
        return bool(self.sess.owner) and secrets.compare_digest(self._browser(), self.sess.owner)

    def _busy(self) -> bool:
        return (self.runner.active() or self.wetbench.active()
                or any(r.active() for r in self.runners.values()))

    def station_runner(self, uid: str) -> Runner:
        return self.sess.station_runner(uid)

    def _station_request(self) -> bool:
        """Requests to /st/<station>/...: that station's robot API (and its run), as if it were
        a robot cell of its own."""
        if not self.path.startswith("/st/"):
            return False
        _, _, uid, rest = (self.path.split("/", 3) + [""])[:4]
        sim = self.sess.sim
        if sim.scene_mode != "free" or uid not in sim.arms:
            self._err("no such station", 404)
            return True
        arm = sim.arms[uid]
        side, _, more = rest.partition("/")
        if side in getattr(arm, "sides", {}):     # one arm of a two-arm robot: /st/<station>/left/...
            arm, rest = arm.sides[side], more
        self.sim = RobotView(sim, arm)
        self.board = self.station_runner(uid).board
        self.path = "/" + rest
        return True

    def _pass_in(self):
        """The website's one-time pass into this lab: swap it for the owner's cookie, then the lab."""
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if not LABS.pass_ok((q.get("pass") or [""])[0]):
            return self._send(403, b"This link has expired or isn't yours. Open your lab from the website again.",
                              "text/plain; charset=utf-8")
        dest = "/"
        robot = (q.get("robot") or [""])[0]
        if re.match(r"^[\w-]{10,64}$", robot):     # a robot share link: the page opens its copy
            dest = f"/?robot={robot}"
        want = (q.get("open") or [""])[0]
        if SAVE.enabled() and re.match(r"^[0-9a-f-]{36}$", want):
            try:
                sess = open_saved(want)
                if sess:
                    SAVE.opened(want)
                    dest = f"/?s={sess.id}"
            except Exception as e:  # noqa: BLE001
                print("could not open a saved session:", e)
        self.send_response(303)
        self.send_header("Set-Cookie", f"wl_lab={LABS.OWNER_KEY}; Path=/; Max-Age=43200; HttpOnly; Secure; SameSite=Lax")
        self.send_header("Location", dest)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _lab_for_user(self):
        """The website (signed-in account): start or find that account's lab. Answers {url, lab}
        when it is ready (no key: the website hands the owner a one-time pass instead)."""
        if not LABS.link_ok(self.headers.get("X-Link-Secret", "")):
            return self._err("not found", 404)
        body = self._body() or {}         # read once: a second read would wait for bytes that never come
        user = str(body.get("user", ""))
        if not re.match(r"^[A-Za-z0-9_-]{1,64}$", user):
            return self._err("bad user", 400)
        try:
            out = LABS.lab_of_user(user) if body.get("find_only") else LABS.claim_lab("user:" + user, user)
        except Exception as e:  # noqa: BLE001
            return self._err(f"could not start a lab: {e}", 503)
        out.pop("key", None)
        return self._json(out)

    def _share_info(self) -> dict | None:
        """The session's share link, for its owner (None where sharing isn't available)."""
        if self.sess.tryout:
            return None
        if not (SAVE.enabled() and SAVE.WEBSITE_URL and self.sess.db_id) or not LABS.owner_ok(self.headers):
            return None
        tok = self.sess.share_token
        return {"on": bool(tok), "link": f"{SAVE.WEBSITE_URL}/s/{tok}" if tok else ""}

    def _watch_in(self):
        """A share link's pass into this lab: the shared session, view only. Swapped for a cookie
        naming that session and its share token, which stops working the moment the owner turns
        sharing off (or on again, which makes a new token)."""
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        d = LABS.watch_pass((q.get("pass") or [""])[0])
        sess = None
        if d and SAVE.enabled():
            try:
                sess = open_saved(d["w"])
            except Exception as e:  # noqa: BLE001
                print("could not open a shared session:", e)
        if not (sess and sess.share_token and secrets.compare_digest(sess.share_token, str(d["t"]))):
            return self._send(403, b"This share link has been turned off.", "text/plain; charset=utf-8")
        self.send_response(303)
        self.send_header("Set-Cookie", f"wl_watch={sess.id}.{sess.share_token}; Path=/; Max-Age=43200; HttpOnly; Secure; SameSite=Lax")
        self.send_header("Location", f"/?s={sess.id}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _watching(self) -> Session | None:
        """The session a share-link viewer may watch (their cookie, while sharing is still on)."""
        import http.cookies
        c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
        sid, _, tok = (c["wl_watch"].value if "wl_watch" in c else "").partition(".")
        sess = get_session(sid)
        return sess if sess and sess.share_token and tok and secrets.compare_digest(sess.share_token, tok) else None

    def _private(self) -> bool:
        """A signed-in account's lab: only its owner, and share-link viewers of a shared session.
        The lab's own run harness (wetlabsim.run_agent) comes in with the lab's eval token, which
        agents never get."""
        return (bool(LABS.OWNER_USER) and not getattr(self, "robot_api", False)
                and not LABS.owner_ok(self.headers) and not self._authed())

    def _view_cookie(self) -> str | None:
        """The front's replay viewer: the run this browser's view pass opens (the owner's, or a
        shared one while its link is still on)."""
        import http.cookies
        c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
        d = LABS.signed(c["wl_view"].value) if "wl_view" in c else None
        if not (d and d.get("k") == "view" and d.get("r")):
            return None
        if d.get("t"):        # a share link: still on?
            try:
                rows = SAVE.sql("select share_token from runs where run_id = $1", [d["r"]])
            except Exception as e:  # noqa: BLE001
                print("could not check a run's share link:", e)
                return None
            if not rows or rows[0]["share_token"] != d["t"]:
                return None
        return d["r"]

    def _claim_lab(self):
        """The visitor's own lab, found by a cookie (no sign-in)."""
        import http.cookies
        c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
        if "wl_owner" not in c:      # the front page sets it; a request without it starts nothing
            return self._err("open the site's front page first", 400)
        owner = c["wl_owner"].value
        try:
            out = LABS.claim_lab(owner)
        except Exception as e:  # noqa: BLE001
            return self._err(f"could not start a lab: {e}", 503)
        body = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _runs_status(self) -> dict:
        out = {uid: {**self.runners[uid].status(), **_run_live(self.sess, uid)} for uid in list(self.runners)}
        for uid, r in list(self.runners.items()):      # a LIBERO run stopped because it passed
            lb = r.info.get("libero") or r.info.get("wetrobo") or {}
            if lb.get("passed") and uid in out and out[uid].get("status") == "stopped":
                out[uid]["status"] = "passed"
        for i, q in enumerate(list(QUEUE)):
            if q["session"] == self.sess.id:
                out[q["station"]] = {"active": False, "queued": i + 1, "task": q["task"], "model": q["model"]}
        for uid in list(self.sess.batches):
            if uid in out:
                out[uid]["batch"] = self.sess.batch_status(uid)
        return out

    def _sessions(self, starter: bool = False) -> dict:
        """This browser's sessions (asked with starter, a browser with none gets the starter
        lab) and the others that are running now: here, and on the public site in other
        visitors' labs."""
        me = self._browser()
        owner = LABS.owner_ok(self.headers)
        if starter and me and owner and not any(x and x.owner == me for x in SESSIONS.values()):
            free = next((x for x in SESSIONS.values() if x and not x.owner), None)
            if free is not None:
                free.owner = me           # the lab's starter session, not yet anyone's
            elif len(SESSIONS) < MAX_SESSIONS:
                new_session(me, default=True)
        live = [x for x in SESSIONS.values() if x is not None]
        if LABS.OWNER_USER:     # a signed-in account's lab is private: its own sessions, or the one shared
            w = None if owner else self._watching()
            mine = sorted((x.summary() for x in live if owner and x.owner == me), key=lambda d: -d["used"])
            older = _older_sessions({x.db_id for x in live if x.db_id}) if owner else []
            return {"mine": mine, "older": older, "live": [{**w.summary(), "url": ""}] if w else [],
                    "max": MAX_SESSIONS, "owner": owner, "loading": len(_LOADING) if owner else 0}
        mine = sorted((x.summary() for x in live if me and x.owner == me), key=lambda d: -d["used"])
        others = [{**x.summary(), "url": ""} for x in live if x.owner != me and x.status() == "working"]
        if LABS.shared():
            try:
                for lab, info in LABS.live_labs().items():
                    if lab == LABS.LAB_ID or not info.get("url"):
                        continue
                    for r in info.get("runs", []):
                        if r.get("session"):
                            others.append({"id": r["session"], "name": r.get("session_name") or "A lab",
                                           "stations": r.get("stations") or 1, "used": r.get("started") or 0,
                                           "status": "working", "task": r.get("task", ""), "url": info["url"]})
            except Exception as e:  # noqa: BLE001
                print("could not list other labs:", e)
        seen, uniq = set(), []
        for o in others:
            if (o["url"], o["id"]) not in seen:
                seen.add((o["url"], o["id"]))
                uniq.append(o)
        return {"mine": mine, "live": uniq, "max": MAX_SESSIONS, "owner": owner}

    def _video_url(self, uid: str, e: dict) -> str | None:
        """A run's video: here while this lab has it, else on the website (saved runs)."""
        if e.get("video") == "ready" and (self.runs_dir / e["run_id"] / "video.mp4").exists():
            return f"/pg/run_video?uid={urllib.parse.quote(uid)}&run={urllib.parse.quote(e['run_id'])}"
        if e.get("video_saved") and SAVE.WEBSITE_URL:
            return f"{SAVE.WEBSITE_URL}/runs/{urllib.parse.quote(e['run_id'])}"
        return None

    def _run_page(self, p: str, qs: dict):
        """One run from a robot's Results list: everything its page shows (/pg/run_page), one of
        its files (/pg/run_file?path=), or a picture the AI looked at (/pg/run_image?n=)."""
        from . import runpage as RP
        uid, run_id = qs.get("uid", [""])[0], qs.get("run", [""])[0]
        hist = self.sess.history.get(uid, [])
        e = next((x for x in hist if x.get("run_id") == run_id), None)
        if e is None or not re.match(r"^[\w.-]{1,120}$", run_id):
            return self._err("no such run", 404)
        run_dir = self.runs_dir / run_id
        if p == "/pg/run_file":
            f = RP.file_path(run_dir, qs.get("path", [""])[0])
            if f is None:
                return self._err("no such file", 404)
            return self._send_file(f, RP.content_type(f))
        if p == "/pg/run_image":
            try:
                img = RP.image(run_dir, int(qs.get("n", ["0"])[0]))
            except ValueError:
                img = None
            if img is None:
                return self._err("no such picture", 404)
            return self._send(200, img[1], img[0])
        page = RP.build(run_dir, e)
        st = self.sess.sim.station(uid)
        page.update(uid=uid, station=st.name if st else uid, video=e.get("video"), video_url=self._video_url(uid, e),
                    can_make=bool(VIDEOS_ON and page["replay"] and self.sess.sim.arms.get(uid) is not None),
                    mine=self._owns())
        # Its batch (Run task N times): every run of it, for the page's run list.
        if e.get("batch"):
            mates = [(u, x) for u, x in self.sess.batch_history(uid) if x.get("batch") == e["batch"]]
            mates.sort(key=lambda ux: ux[1].get("index") or 0)
            page["runs"] = [{"run_id": x["run_id"], "uid": u, "index": x.get("index"), "ok": bool(x.get("ok")),
                             "status": x.get("status"), "reason": x.get("reason"), "seconds": x.get("seconds"),
                             "cost_usd": x.get("cost_usd"),
                             "station": (self.sess.sim.station(u).name if self.sess.sim.station(u) else "")}
                            for u, x in mates]
            page["batch_total"] = e.get("of")
        return self._json(page)

    def _send_file(self, path: pathlib.Path, ctype: str):
        """A file, with byte ranges (a video player seeks with them)."""
        if not path.is_file():
            return self._err("not ready", 404)
        size = path.stat().st_size
        m = re.match(r"^bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        start, end = 0, size - 1
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(size - 1, int(m.group(2))) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
        with open(path, "rb") as f:
            f.seek(start)
            body = f.read(end - start + 1)
        self.send_response(206 if m and (m.group(1) or m.group(2)) else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        if m and (m.group(1) or m.group(2)):
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "private, max-age=3600")
        self.end_headers()
        self.wfile.write(body)
        return None

    def _settings_info(self) -> dict:
        """The Scene settings panel: what each setting is now, the Playground's own value, MuJoCo's
        default, and this session's changes."""
        global _LAB_DEFAULTS
        if _LAB_DEFAULTS is None:
            from . import world as W
            _LAB_DEFAULTS = ST.read_model(W.build([], []))
        with self.sim.lock:
            now = ST.read_model(self.sim.m)
        cfg = self.sim.settings
        mats = {c: {**ST.material(_mat_base(c), c, cfg)} for c in ST.MATERIALS}
        mats = {c: {k: list(v) if isinstance(v, tuple) else v for k, v in d.items() if k in ST.MAT_FIELDS}
                for c, d in mats.items()}
        lab_mats = {c: {k: list(v) if isinstance(v, tuple) else v for k, v in _mat_base(c).items() if k in ST.MAT_FIELDS}
                    for c in ST.MATERIALS}
        return {"ok": True, "mode": self.sim.scene_mode, "current": {**now, "materials": mats},
                "playground": {**_LAB_DEFAULTS, "materials": lab_mats}, "mujoco": ST.mujoco_defaults(),
                "changes": ST.jsonable(cfg),
                "schema": {"options": [{"name": n, "label": l, "kind": k, "extra": e, "group": g}
                                       for n, l, k, e, g in ST.OPTIONS],
                           "enums": ST.ENUMS, "disable": ST.DISABLE, "enable": ST.ENABLE,
                           "act_groups": ST.ACT_GROUPS, "materials": ST.MATERIALS, "condims": list(ST.CONDIMS)},
                "doc": ST.DOC}

    def _scenegen(self, what: str, b: dict):
        """Describe a scene (playground/scenegen.py): the models it can use, the model's pick of
        robots and objects, then the build on a free spot of the floor, Stop and Undo."""
        s, cur = self.sim, getattr(self.sess, "scenegen", None)
        if what == "info":
            return self._json({"ok": True, "models": SG.models(PUBLIC), "max_robots": SG.MAX_ROBOTS,
                               "from_run": SG.FROM_RUN, "build": cur.status() if cur else None,
                               "recent": SG.recent_prompts(PUBLIC)})
        if what == "status":
            return self._json({"ok": True, "build": cur.status() if cur else None})
        if what == "stop":
            if cur is not None:
                cur.stop = True
            return self._json({"ok": True})
        if what == "hl":               # the person points at one thing in the build's list: its outline lights up
            if cur is not None and hasattr(cur, "items"):
                cur.hl = int(b.get("i", -1)) if str(b.get("i", "")).lstrip("-").isdigit() else -1
                cur._draw()
            return self._json({"ok": True})
        if what == "undo":
            if cur is None or cur.id != b.get("id"):
                return self._json({"ok": False, "error": "nothing to undo"})
            err = cur.undo()
            return self._json({"ok": not err, "error": err or ""})
        if s.scene_mode != "free":
            return self._json({"ok": False, "error": "scenes are built in free play"})
        if what == "photo":            # a scene from a photo (photoscene.py): every object AI-made, no robot
            model = str(b.get("model") or "")
            if model not in {m["id"] for m in SG.models(PUBLIC)}:
                return self._json({"ok": False, "error": "Connect an Anthropic or OpenAI account in Settings to build a scene."})
            if self._busy():
                return self._json({"ok": False, "error": "A robot is working on a task. Stop it first to build a scene."})
            if _scene_building(cur):
                return self._json({"ok": False, "error": "a scene is already being built"})
            try:
                photo, _ = PS.jpeg_from_data_url(str(b.get("photo") or ""))
            except SG.ModelError as e:
                return self._json({"ok": False, "error": str(e)[:1].upper() + str(e)[1:] + "."})
            rec = PS.keep_photo(os.urandom(4).hex(), photo, PGHandler.runs_dir)
            self.sess.photos = (getattr(self.sess, "photos", None) or []) + [rec]
            build = PS.PhotoBuild(s, self.sess, photo, str(b.get("note") or "").strip()[:1000], model, PUBLIC, rec)
            rec["build"] = build.id
            self.sess.scenegen = build
            build.start()
            return self._json({"ok": True, "build": build.status()})
        if what == "preset":           # a ready-made scene from Add station: no prompt, no model
            name = str(b.get("name") or "")
            if name not in SG.PRESETS:
                return self._json({"ok": False, "error": "no such scene"})
            if self._busy():
                return self._json({"ok": False, "error": "A robot is working on a task. Stop it first to add a scene."})
            if _scene_building(cur):
                return self._json({"ok": False, "error": "a scene is already being built"})
            build = SG.Build(s, self.sess, "", SG.preset_pick(name), "", PUBLIC, preset=name)
            self.sess.scenegen = build
            build.start()
            return self._json({"ok": True, "build": build.status()})
        model = str(b.get("model") or "")
        if model not in {m["id"] for m in SG.models(PUBLIC)}:
            return self._json({"ok": False, "error": "Connect an Anthropic or OpenAI account in Settings to build a scene."})
        prompt = str(b.get("prompt") or "").strip()[:2000]
        if not prompt:
            return self._json({"ok": False, "error": "describe the scene first"})
        if what == "pick":
            try:
                return self._json({"ok": True, "pick": SG.pick(prompt, model, PUBLIC)})
            except SG.ModelError as e:
                return self._json({"ok": False, "error": str(e)[:1].upper() + str(e)[1:] + "."})
        if what == "go":               # straight from the words to the scene: the model picks, then it builds
            if self._busy():
                return self._json({"ok": False, "error": "A robot is working on a task. Stop it first to build a scene."})
            if _scene_building(cur):
                return self._json({"ok": False, "error": "a scene is already being built"})
            SG.remember_prompt(prompt, PUBLIC)
            build = SG.Build(s, self.sess, prompt, None, model, PUBLIC)
            self.sess.scenegen = build
            build.start()
            return self._json({"ok": True, "build": build.status()})
        if what == "build":
            if self._busy():
                return self._json({"ok": False, "error": "A robot is working on a task. Stop it first to build a scene."})
            if _scene_building(cur):
                return self._json({"ok": False, "error": "a scene is already being built"})
            pick = SG.clean_pick(b.get("pick") or {})
            if not pick["robots"]:
                return self._json({"ok": False, "error": "a scene needs at least one robot"})
            build = SG.Build(s, self.sess, prompt, pick, model, PUBLIC)
            self.sess.scenegen = build
            build.start()
            return self._json({"ok": True, "build": build.status()})
        return self._err("not found", 404)

    # The user's own scene edits, which Undo takes back (the scene from before each is kept).
    UNDOABLE = ("/pg/place", "/pg/move", "/pg/rotate", "/pg/translate", "/pg/orient", "/pg/remove", "/pg/remove_many",
                "/pg/selection", "/pg/duplicate_many", "/pg/clear", "/pg/station/add", "/pg/station/move",
                "/pg/station/rotate", "/pg/station/place_robot", "/pg/station/duplicate", "/pg/station/swap",
                "/pg/station/remove", "/pg/station/remove_copies",
                "/pg/scenegen/preset", "/pg/scenegen/build", "/pg/scenegen/photo", "/pg/scenegen/go")

    def _json(self, obj, code=200):
        pre = self.__dict__.pop("_undo_pre", None)
        if pre is not None and code == 200 and isinstance(obj, dict) and obj.get("ok"):
            self.sess.push_undo(pre)
            self.sim.mark_user_edits(pre)     # what this edit moved is the user's: Reset leaves it
        return super()._json(obj, code)

    def _scene3d(self) -> dict:
        """The 3D view's world (scene3d.scene). An edit that rebuilt the world sends it back with
        its reply, so the page needn't ask again (and wait for a free connection) to draw it."""
        with self.sim.lock:
            m, ver = self.sim.m, self.sim._model_ver
            ro = getattr(self.sim, "readouts", None)
        out = S3.scene(m, ver)
        out["floorfx"] = self.sim.scene_mode == "free"      # the Tron floor, drawn by the page
        out["lcd"] = ro.colors if ro else []                 # scales' screen digits: lit, unlit colours
        return out

    def _model_for(self, qs) -> "mujoco.MjModel":
        """The model a mesh, texture or skin request means: this session's world, or with
        ?item=, the model of that one library object (scene3d.item_model: a drag preview)."""
        item = (qs.get("item") or [""])[0]
        if item:
            try:
                return S3.item_model(item)[0]
            except (KeyError, FileNotFoundError):
                raise RobotError("no such object")
        return self.sim.m

    # What the copy of a shared robot may still do: look around, pick, give its robot tasks, stop
    # them, play or pause physics, and put back what its runs moved. Nothing that edits the scene.
    TRYOUT_OK = ("/pg/camera", "/pg/ghost/clear", "/pg/pick", "/pg/select", "/pg/station/select", "/pg/drafts",
                 "/pg/play", "/pg/pause", "/pg/stop", "/pg/reset", "/pg/station/reset", "/pg/station/remove_copies",
                 "/pg/run_video/make", "/pg/active")

    def _tryout_ok(self) -> bool:
        p = re.sub(r"^/s/[^/]+", "", urllib.parse.urlparse(self.path).path).rstrip("/")
        if not p.startswith("/pg/"):
            return True               # /st/... (a station's robot API) has its own run-token checks
        return p in self.TRYOUT_OK     # (which robot: checked where each names one, _not_tryout_robot)

    def _not_tryout_robot(self, uid) -> bool:
        """A shared robot's copy: only that robot (and its run copies) may be picked or run."""
        return bool(self.sess.tryout) and uid not in self.sess.tryout_robots()

    def _locked(self) -> str:
        if self.sim.scene_mode == "wetlab":
            return "the wet lab bench is fixed for a fair test: switch to Free play to build your own"
        if self.runner.active() or any(r.active() for r in self.runners.values()):
            return "the scene is locked while an AI is running; stop the run to edit"
        b = getattr(self.sess, "scenegen", None)
        if b is not None and b.status()["active"]:
            return "a scene is being built; wait for it to finish or stop it"
        if not self.sim.paused:
            return "the scene is locked while playing; pause to edit"
        return ""

    def do_GET(self):
        LABS.touch()
        if FRONT:
            path = urllib.parse.urlparse(self.path).path
            if SAVE.WEBSITE_URL and path in ("/", "/live", "/pg/runs"):
                # The website is the way in now (sign-in, your sessions and runs, shared links).
                self.send_response(302)
                self.send_header("Location", SAVE.WEBSITE_URL + ("/runs" if path == "/pg/runs" else "/"))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            if path == "/view":         # the website's pass to replay one run: kept as a cookie
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                tok = (q.get("pass") or [""])[0]
                run = LABS.view_pass(tok)
                if not run:
                    return self._send(403, b"This replay link has expired. Open it from the website again.",
                                      "text/plain; charset=utf-8")
                self.send_response(303)
                self.send_header("Set-Cookie", f"wl_view={tok}; Path=/; Max-Age=7200; HttpOnly; Secure; SameSite=Lax")
                self.send_header("Location", f"/viewer?run={urllib.parse.quote(run)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            if SAVE.WEBSITE_URL and (path == "/viewer" or path.startswith("/runs/")):
                want = (urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("run") or [""])[0] \
                    if path == "/viewer" else urllib.parse.unquote(path.split("/")[2])
                if not want or self._view_cookie() != want:
                    return self._err("this replay is private: open it from the website", 403)
            if path in ("/", "/live"):
                # The visitor's cookie is set with the page, so every lab request after it carries
                # it: a repeated or retried request finds the same lab instead of starting another.
                hdr = {} if "wl_owner=" in self.headers.get("Cookie", "") else {
                    "Set-Cookie": f"wl_owner={secrets.token_urlsafe(18)}; Path=/; Max-Age=2592000; HttpOnly; Secure; SameSite=Lax"}
                return self._send(200, (HERE / "static" / "front.html").read_bytes(), "text/html; charset=utf-8", hdr)
            if path == "/api/live":     # public: only runs whose session is shared
                if SAVE.WEBSITE_URL:
                    return self._json({"labs": [{**x, "runs": [r for r in x["runs"] if r.get("share")]}
                                                for x in LABS.live_list()["labs"]]})
                return self._json(LABS.live_list())
        elif LABS.OWNER_USER and urllib.parse.urlparse(self.path).path == "/auth":
            return self._pass_in()
        elif LABS.OWNER_USER and urllib.parse.urlparse(self.path).path == "/watch":
            return self._watch_in()
        elif LABS.shared() and urllib.parse.urlparse(self.path).path in ("/pg/runs", "/viewer") \
                or LABS.shared() and self.path.startswith("/runs/"):
            # Everyone's runs share a volume: a hosted lab doesn't list or replay them (the
            # website does, for each run's owner and its share links).
            return self._err("past runs are on the website", 404)
        p0 = urllib.parse.urlparse(self.path).path.rstrip("/") or "/"
        if p0 in ("/", "/playground") or p0.startswith("/pg/static/"):
            pass                          # the page itself needs no session
        elif p0 == "/pg/sessions":
            try:
                return self._json(self._sessions("starter=1" in self.path))
            except RobotError as e:
                return self._err(str(e), 503)
        elif not self._bind_session():
            return None
        if self._station_request():
            if self.path.startswith("/pg/"):
                return self._err("not found", 404)
            return Handler.do_GET(self)
        url = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(url.query)
        p = url.path.rstrip("/") or "/"
        try:
            if p in ("/", "/playground"):
                return self._send(200, _page(), "text/html; charset=utf-8")
            if p == "/pg/layout":
                if self.sess.tryout:        # a shared robot's copy stays locked: no copying it out
                    return self._err("this scene was shared with you to run tasks; it can't be copied", 403)
                # Public (anyone may copy a lab they can watch), readable from another lab's page.
                return self._send(200, json.dumps(self.sess.layout()).encode(), "application/json",
                                  {"Access-Control-Allow-Origin": "*"})
            if p == "/pg/runs":
                return self._send(200, _runs_page(self._list_runs(), self.runs_dir).encode(), "text/html; charset=utf-8")
            if p == "/viewer":
                from wetlabsim.server import VIEWER_PATH
                return self._send(200, VIEWER_PATH.read_bytes(), "text/html; charset=utf-8")
            if p.startswith("/pg/static/"):
                rel = p[len("/pg/static/"):]
                # flat files, plus the benchmarks' pictures in static/libero/ and static/wetrobo/
                sub = rel.split("/")[0] + "/" if rel.split("/")[0] in ("libero", "wetrobo") and "/" in rel else ""
                f = HERE / "static" / (sub + pathlib.Path(rel).name)
                if f.is_file():
                    import mimetypes
                    return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream",
                                      {"Cache-Control": "max-age=3600"})
                return self._err("not found", 404)
            if p == "/pg/account":
                if not LABS.owner_ok(self.headers):
                    return self._err("only this lab's owner can see its settings", 403)
                return self._json(self._account_info(fresh=True))
            if p == "/pg/catalog":
                return self._json({"tabs": catalog.TABS, "tree": catalog.CATEGORY_TREE, "items": catalog.available(), "robots": catalog.robots(),
                                   "models": [{**{k: m[k] for k in ("id", "label", "via", "provider") if k in m},
                                               **({"needs": _needs(m)} if _needs(m) else {})}
                                              for m in MODELS if not PUBLIC or m["agent"] in _site_agents()],
                                   "max_run_minutes": ACCT.MAX_MINUTES,
                                   "time_limit": TIME_LIMIT, "public": PUBLIC,
                                   "free_time_limit": FREE_TIME_LIMIT, "max_active": MAX_ACTIVE if PUBLIC else 0,
                                   "owner": LABS.owner_ok(self.headers), "front": LABS.FRONT_URL,
                                   "website": SAVE.WEBSITE_URL if LABS.OWNER_USER else "",
                                   "lab_url": LABS.LAB_URL})
            if p.startswith("/pg/thumb/"):
                if AI.is_ai(pathlib.Path(p).stem):      # an AI-made object: a plain picture of its kind
                    return self._send(200, AI.THUMB_SVG.encode(), "image/svg+xml", {"Cache-Control": "max-age=86400"})
                f = catalog.ASSETS / pathlib.Path(p).stem / "thumb.png"
                if f.is_file():
                    return self._send(200, f.read_bytes(), "image/png", {"Cache-Control": "max-age=86400"})
                return self._err("not found", 404)
            if p == "/pg/scene":         # sel: the object the page has selected (its place, for Move)
                info = self.sim.scene_info(sel=(qs.get("sel") or [None])[0]) if self.sim.scene_mode == "free" \
                    else self.sim.scene_info()
                runs = self._runs_status() if info["mode"] == "free" else {}
                if self.sess.tryout and info["mode"] == "free":     # a shared robot: only it is shown to pick
                    mine = self.sess.tryout_robots()
                    info["robots"] = [r for r in info.get("robots") or [] if r.get("id") in mine]
                    if info.get("active") not in mine and info["robots"]:
                        info["active"] = info["robots"][0]["id"]
                run = runs.get(info["active"], {"active": False}) if info["mode"] == "free" else self.runner.status()
                return self._json({**info, "run": run, "runs": runs, "locked": self._locked(),
                                   "undo": len(self.sess.undo), "redo": len(self.sess.redo),
                                   "wetbench": self.wetbench.status(),
                                   "session": {"id": self.sess.id, "name": self.sess.name,
                                               "mine": self._owns(), "tryout": self.sess.tryout}, "stale": LABS.stale(),
                                   "unsent": self.sess.unsent, "share": self._share_info(),
                                   "idle_left": LABS.idle_left()})
            if p == "/pg/run_timeline":     # a robot's latest run (or one of its past runs), for the run popup
                return self._json(_run_timeline(self.sess, qs.get("uid", [""])[0], qs.get("run", [""])[0]))
            if p == "/pg/results":          # a robot's finished runs, newest first, for its Results tab
                uid = qs.get("uid", [""])[0]
                runs = []
                for u, e in reversed(self.sess.batch_history(uid)):
                    x = {k: v for k, v in e.items() if k != "run"}
                    x["uid"] = u
                    if self._video_url(u, e):
                        x["video_url"] = self._video_url(u, e)
                    runs.append(x)
                return self._json({"ok": True, "runs": runs, "batch": self.sess.batch_status(uid)})
            if p in ("/pg/run_page", "/pg/run_file", "/pg/run_image"):   # one past run's results page
                return self._run_page(p, qs)
            if p == "/pg/run_video":        # one of a robot's run videos (only runs in its Results list)
                uid, run_id = qs.get("uid", [""])[0], qs.get("run", [""])[0]
                if not any(e.get("run_id") == run_id for e in self.sess.history.get(uid, [])) \
                        or not re.match(r"^[\w.-]{1,120}$", run_id):
                    return self._err("no such run", 404)
                return self._send_file(self.runs_dir / run_id / "video.mp4", "video/mp4")
            if p == "/pg/settings":
                return self._json(self._settings_info())
            if p == "/pg/wetlab":
                return self._json({"tasks": [{"id": t.id, "title": t.title, "prompt": t.prompt,
                                              "needs_answer": t.needs_answer} for t in WT.TASKS.values()],
                                   "task": self.sim.wetlab_task, "time_limit": WL.TIME_LIMIT,
                                   "scores": self.wetbench.scoreboard()})
            if p == "/pg/wetrobo":          # WetRobo's tasks and labs (for + Station > Benchmarks) and its scores
                return self._json({"paper": WR.PAPER,
                                   "tasks": [{"id": t.id, "title": t.title, "language": t.language,
                                              "goal": list(t.goal), "done_when": WR.done_when(t)} for t in WR.TASKS.values()],
                                   "labs": [{"id": k, "kind": v[0], "label": v[1], "blurb": v[2]} for k, v in WR.LABS.items()],
                                   "robots": [{"id": r, "label": WR.ROBOT_NAMES[r], "blurb": WR.ROBOT_BLURBS[r]}
                                              for r in WR.ROBOTS],
                                   "scores": WR.board(self.sess.wetrobo.rows())})
            if p == "/pg/libero":           # LIBERO's tasks (for + Station > Benchmarks) and its scores
                suites = [{"id": k, "name": n, "blurb": bl,
                           "tasks": [{"id": t.id, "index": t.index, "language": t.language,
                                      "goal": LB.goal_parts(t), "done_when": LB.done_when(t),
                                      "setups": t.n_setups, "room": LB.room_kind(t)} for t in LB.tasks(k)]}
                          for k, n, bl in LB.SUITES]
                study = qs.get("study", ["0"])[0] == "1"
                out = {"suites": suites, "suite_board": self.bench.suite_board(study), "rooms": LB.rooms()}
                if qs.get("task"):
                    out["scores"] = self.bench.scoreboard(qs["task"][0])
                return self._json(out)
            # The main view drawn in the browser (scene3d): the scene once, then a pose stream.
            # No waiting on the simulator's lock here: a compiled model never changes, and a world
            # with soft objects keeps the lock busy enough that these requests could wait for ages.
            if p == "/pg/scene3d":
                return self._json(self._scene3d())
            if p == "/pg/item3d":
                # One library object on its own, for the page to draw while it is dragged in.
                try:
                    _, sc = S3.item_model((qs.get("item") or [""])[0])
                except (KeyError, FileNotFoundError):
                    return self._err("no such object", 404)
                return self._json(sc)
            if p.startswith("/pg/skin/"):
                m, i = self._model_for(qs), int(pathlib.Path(p).stem)
                if not 0 <= i < m.nskin:
                    return self._err("no such skin", 404)
                data = S3.skin_cached(m, i)
                hdr = {"Cache-Control": "no-cache"}
                if "gzip" in self.headers.get("Accept-Encoding", ""):
                    import gzip
                    data, hdr["Content-Encoding"] = gzip.compress(data, 5), "gzip"
                return self._send(200, data, "application/octet-stream", hdr)
            if p == "/pg/meshes":
                # Several meshes in one answer, named by their content hashes (scene3d's meshhash):
                # for each, its length (uint32, 0xFFFFFFFF if this world has no such mesh) and mesh_bin.
                want = [h for h in (qs.get("h") or [""])[0].split(",") if re.match(r"^[0-9a-f]{16}$", h)][:400]
                parts = []
                for b in S3.mesh_by_hash(self._model_for(qs), want):
                    parts += [struct.pack("<I", 0xFFFFFFFF)] if b is None else [struct.pack("<I", len(b)), b]
                data = b"".join(parts)
                hdr = {"Cache-Control": "private, max-age=86400"}   # the URL names the contents
                if "gzip" in self.headers.get("Accept-Encoding", ""):
                    import gzip
                    data, hdr["Content-Encoding"] = gzip.compress(data, 4), "gzip"
                return self._send(200, data, "application/octet-stream", hdr)
            if p.startswith("/pg/mesh/") or p.startswith("/pg/tex/"):
                m = self._model_for(qs)
                i = int(pathlib.Path(p).stem)
                if p.startswith("/pg/tex/") and qs.get("h"):      # by its contents: this world's own index for it
                    i = S3.tex_index(m, qs["h"][0], i)
                if not 0 <= i < (m.nmesh if p.startswith("/pg/mesh/") else m.ntex):
                    return self._err("not in this world", 404)
                data, ctype = ((S3.mesh_bin(m, i), "application/octet-stream") if p.startswith("/pg/mesh/")
                               else (S3.tex_cached(m, i), "image/png"))
                hdr = {"Cache-Control": "max-age=86400"}       # the URL carries the content's hash
                if "gzip" in self.headers.get("Accept-Encoding", "") and ctype != "image/png":
                    import gzip
                    data, hdr["Content-Encoding"] = gzip.compress(data, 5), "gzip"
                return self._send(200, data, ctype, hdr)
            if p == "/pg/poses.sse":
                return self._pose_stream()
            if p == "/pg/view.mjpg":
                return self._view_stream()
            if p == "/pg/view.jpg":
                _, jpg = self.sim.latest_frame(int(qs.get("after", ["0"])[0]), 2.0)
                return self._send(200, jpg, "image/jpeg")
            return super().do_GET()
        except RobotError as e:
            return self._err(str(e))
        except (BrokenPipeError, ConnectionResetError):
            return None

    def _pose_stream(self):
        """Server-sent events, ~30 a second: every body's pose, the view's overlay shapes and the
        server's camera (for glides and presets). Ends when the browser goes away."""
        s = self.sim
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            while True:
                t0 = time.time()
                LABS.touch()
                s._glide_step()
                with s.lock:
                    xpos, xquat, ver = s.d.xpos.copy(), s.d.xquat.copy(), s._model_ver
                    lcd = s.readouts.bits if getattr(s, "readouts", None) else ""
                    c = s.view
                    cam = {"lookat": [round(float(v), 4) for v in c.lookat], "distance": round(float(c.distance), 4),
                           "azimuth": round(float(c.azimuth), 3), "elevation": round(float(c.elevation), 3)}
                shapes = list(s.overlay) + list(s.zone) + s._selection_overlay()
                frame = S3.poses(xpos, xquat, {"v": str(ver), "t": round(float(s.d.time), 3), "cam": cam,
                                               "camgen": s.view_gen, "gliding": s._glide is not None,
                                               "shapes": shapes, "paused": s.paused, "lcd": lcd})
                self.wfile.write(b"data: " + frame.encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(max(0.0, 1 / 30 - (time.time() - t0)))
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _view_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = 0
        try:
            while True:
                seq, jpg = self.sim.latest_frame(seq, 1.0)
                if not jpg:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self):
        LABS.touch()
        if FRONT:
            if urllib.parse.urlparse(self.path).path == "/api/lab-for-user":
                return self._lab_for_user()
            if urllib.parse.urlparse(self.path).path == "/api/lab":
                if SAVE.WEBSITE_URL:
                    return self._err("sign in on the website to get a lab", 403)
                return self._claim_lab()
            return self._err("not found", 404)      # the front runs no labs of its own
        # Someone else's lab: watch only. Changes need the key the owner's link carries.
        if (urllib.parse.urlparse(self.path).path.startswith("/pg/") and not getattr(self, "robot_api", False)
                and not LABS.owner_ok(self.headers)):
            return self._err("this lab is someone else's: you can watch it, not change it", 403)
        if not getattr(self, "robot_api", False):
            LABS.active()          # the owner did something: the lab is in use
        if re.sub(r"^/s/[^/]+", "", urllib.parse.urlparse(self.path).path).rstrip("/") == "/pg/active":
            self._body()
            return self._json({"ok": True, "idle_left": LABS.idle_left()})
        if urllib.parse.urlparse(self.path).path.rstrip("/") == "/pg/sessions/new":
            return self._new_session()
        if urllib.parse.urlparse(self.path).path.rstrip("/") == "/pg/sessions/delete":
            return self._delete_session()
        if urllib.parse.urlparse(self.path).path.rstrip("/") == "/pg/sessions/open":
            return self._open_older()
        if urllib.parse.urlparse(self.path).path.rstrip("/") == "/pg/sessions/robot":
            return self._open_robot()
        if urllib.parse.urlparse(self.path).path.rstrip("/") == "/pg/account":
            return self._account_change()
        if not self._bind_session():
            return None
        # Someone else's session: watch only.
        if (urllib.parse.urlparse(self.path).path.startswith("/pg/") and not getattr(self, "robot_api", False)
                and not self._owns()):
            self._body()
            return self._err("this session is someone else's: you can watch it, not change it", 403)
        if self.sess.tryout and not getattr(self, "robot_api", False) and not self._tryout_ok():
            self._body()
            return self._err("This robot was shared with you: you can give it tasks, but not change the scene.", 403)
        if not getattr(self, "robot_api", False):
            self.sess.used = time.time()
        # With a robot API running, robot commands are only taken there, with a run token.
        tail = re.sub(r"^(/s/[^/]+)?(/st/[^/]+)?(/left|/right)?", "", urllib.parse.urlparse(self.path).path).rstrip("/")
        if ROBOT_API_URL and not getattr(self, "robot_api", False) and tail in RA.ROBOT_COMMANDS:
            return self._err("robot commands go through the robot API, with a run token", 403)
        if urllib.parse.urlparse(self.path).path.endswith("/eval/robot_token/revoke"):
            if not self._authed():
                return self._err("evaluator token required", 403)
            RA.TOKENS.revoke(self._body().get("token"))
            return self._json({"ok": True})
        if urllib.parse.urlparse(self.path).path.endswith("/eval/robot_token"):
            # An orchestrator running elsewhere (with the evaluator's token) asks for a run token
            # for the robot this URL names.
            if not self._authed():
                return self._err("evaluator token required", 403)
            self._body()      # read it all: an unread request body makes the close drop the reply
            prefix = urllib.parse.urlparse(self.path).path[:-len("/eval/robot_token")]
            # The session the URL named (its /s/<id> was taken off the path above): without it
            # the token would open that station in the oldest session instead.
            return self._json({"ok": True, "token": RA.TOKENS.issue(f"/s/{self.sess.id}{prefix}", run="external")})
        if self._station_request():
            if self.path.startswith("/pg/"):
                return self._err("not found", 404)
            return Handler.do_POST(self)
        p = urllib.parse.urlparse(self.path).path.rstrip("/")
        if not p.startswith("/pg/"):
            return super().do_POST()
        try:
            b = self._body()
            s = self.sim
            s.use_camera(b.get("cam"))       # a page drawing its own view picks through its camera
            if p == "/pg/camera":
                s.orbit(float(b.get("azimuth", 0)), float(b.get("elevation", 0)), float(b.get("zoom", 1.0)),
                        tuple(b.get("pan", (0.0, 0.0))))
                if "move" in b:
                    k = 0.05 * s.view.distance       # one step: about a grid square at the usual distance
                    s.move_camera(*(float(v) * k for v in b["move"]))
                if "aspect" in b:
                    s.set_view_aspect(float(b["aspect"]))
                if "preset" in b:
                    self._camera_preset(b["preset"])
                return self._json({"ok": True})
            if p == "/pg/probe":
                lock = self._locked()
                if lock:
                    return self._json({"valid": False, "reason": lock})
                return self._json(s.probe(b["item"], float(b["u"]), float(b["v"]), float(b.get("yaw", 0.0)),
                                          b.get("uid"), bool(b.get("preview"))))
            if p == "/pg/ghost/clear":
                s.clear_ghost()
                return self._json({"ok": True})
            if p == "/pg/pick":
                out = s.pick(float(b["u"]), float(b["v"]))
                s.selected = out.get("uid") if out["kind"] == "object" else None
                if out.get("station") and s.scene_mode == "free" and out["station"] != s.active_station \
                        and not self._not_tryout_robot(out["station"]):
                    s.active_station = out["station"]
                    s.frame_station()
                return self._json(out)
            if p == "/pg/select":
                s.selected = b.get("uid") if b.get("uid") not in (None, "robot") else None
                return self._json({"ok": True})
            if p == "/pg/conveyor":         # a conveyor's speed: the user's alone (the robot's AI has no way to it)
                if s.scene_mode != "free":
                    return self._json({"ok": False, "error": "this scene can't be edited"})
                try:
                    pre = s.scene_state()
                    speed = s.set_conveyor(str(b.get("uid", "")), float(b.get("speed", 0.0)))
                except (TypeError, ValueError):
                    return self._json({"ok": False, "error": "speed must be a number"})
                except RobotError as e:
                    return self._json({"ok": False, "error": str(e)})
                self._undo_pre = pre
                return self._json({"ok": True, "speed": speed})
            if p == "/pg/station/select":
                if s.station(b["uid"]) is None or self._not_tryout_robot(b["uid"]):
                    return self._json({"ok": False, "error": "no such station"})
                s.active_station = b["uid"]
                s.selected = None
                if b.get("frame", True):     # glide: False when the page already glides there itself
                    s.frame_station(glide=bool(b.get("glide", True)))
                return self._json({"ok": True})
            if p == "/pg/station/probe":
                lock = self._locked()
                if lock:
                    s.clear_ghost()
                    return self._json({"valid": False, "reason": lock})
                return self._json(s.probe_station(float(b["u"]), float(b["v"]), float(b.get("yaw", 0.0)), b.get("uid"),
                                                  b.get("kind"), b.get("robot")))
            if p in self.UNDOABLE and s.scene_mode == "free":
                self._undo_pre = s.scene_state()      # kept if the edit goes through (_json)
            if p.startswith("/pg/scenegen/"):
                return self._scenegen(p[len("/pg/scenegen/"):], b)
            lock = self._locked()
            if p in ("/pg/undo", "/pg/redo"):
                # hold: physics stops for the moment the edit takes, then plays on (as the page's
                # own pause / play around it did, in one request instead of three).
                with QUEUE_LOCK:
                    waiting = any(q["session"] == self.sess.id for q in QUEUE)
                resume = bool(b.get("hold")) and not s.paused and not self._busy() and not waiting
                if resume:
                    s.pause()
                    lock = self._locked()
                try:
                    if lock:
                        return self._json({"ok": False, "error": lock})
                    back = p == "/pg/undo"
                    src = self.sess.undo if back else self.sess.redo
                    if not src or s.scene_mode != "free":
                        return self._json({"ok": False, "error": "Nothing to undo." if back else "Nothing to redo."})
                    now = s.scene_state()
                    s.restore_scene(src.pop())
                    (self.sess.redo if back else self.sess.undo).append(now)
                    s.mark_user_edits(now)
                    gone = set(self.runners) - {st.uid for st in s.stations}
                    for u in gone:
                        if not self.runners[u].active():
                            self.runners.pop(u, None)
                finally:
                    if resume:
                        s.play()
                return self._json({"ok": True, "undo": len(self.sess.undo), "redo": len(self.sess.redo),
                                   "scene3d": self._scene3d()})
            if (p in ("/pg/place", "/pg/move", "/pg/remove", "/pg/remove_many", "/pg/duplicate_many", "/pg/selection", "/pg/rotate", "/pg/orient", "/pg/translate", "/pg/clear") or p.startswith("/pg/station/")) and lock:
                # Rename and Share any time; Reset while physics plays too, but not while an AI works.
                if p not in ("/pg/station/rename", "/pg/station/share") and not (p in ("/pg/station/reset", "/pg/station/remove_copies")
                                                      and self.sim.paused is False and not self._busy()):
                    return self._json({"ok": False, "error": lock})
            if p == "/pg/station/add":
                kind = b.get("kind", "table")
                spot = s.probe_station(float(b["u"]), float(b["v"]), float(b.get("yaw", 0.0)), kind=kind,
                                       robot=b.get("robot", "franka"))
                s.clear_ghost()
                if not spot.get("valid"):
                    return self._json({"ok": False, "error": spot.get("reason") or "can't go there"})
                uid = s.add_station(b.get("robot", "franka"), spot["pos"], float(b.get("yaw", 0.0)), kind,
                                    task=str(b.get("task") or ""), free=bool(b.get("free")),
                                    ground=float(spot.get("ground") or 0.0), check=True)
                s.frame_station(uid)
                return self._json({"ok": True, "uid": uid, "scene3d": self._scene3d()})
            if p == "/pg/station/move":
                st = s.station(b["uid"])
                if st is None:
                    return self._json({"ok": False, "error": "no such station"})
                yaw = float(b.get("yaw", st.yaw))
                if "u" in b:
                    spot = s.probe_station(float(b["u"]), float(b["v"]), yaw, st.uid)
                else:
                    spot = s.station_spot(st.pos[0], st.pos[1], yaw, st.uid)
                s.clear_ghost()
                if not spot.get("valid"):
                    return self._json({"ok": False, "error": spot.get("reason") or "can't go there"})
                s.move_station(st.uid, spot["pos"], yaw)
                return self._json({"ok": True})
            if p == "/pg/station/rotate":
                st = s.station(b["uid"])
                if st is None:
                    return self._json({"ok": False, "error": "no such station"})
                import math
                yaw = st.yaw + math.radians(float(b.get("degrees", 90)))
                spot = s.station_spot(st.pos[0], st.pos[1], yaw, st.uid)
                if not spot.get("valid"):
                    return self._json({"ok": False, "error": spot.get("reason") or "no room to turn it"})
                s.move_station(st.uid, st.pos, yaw)
                return self._json({"ok": True})
            if p == "/pg/station/place_robot":   # the robot alone: base to world x, y (m), mount z (m), heading (deg)
                if s.station(b.get("uid")) is None:
                    return self._json({"ok": False, "error": "no such station"})
                import math
                kw = {k: float(b[k]) for k in ("x", "y", "z") if b.get(k) is not None}
                if b.get("heading") is not None:
                    kw["heading"] = math.radians(float(b["heading"]))
                elif b.get("turn") is not None:          # by some degrees
                    st = s.station(b["uid"])
                    kw["heading"] = st.yaw + st.robot_turn + math.radians(float(b["turn"]))
                if b.get("home"):                        # back where its station puts it
                    st = s.station(b["uid"])
                    x, y, _ = st.to_world(*st.home_xy)
                    kw = {"x": x, "y": y, "z": st.home_z, "heading": st.yaw}
                s.place_robot(b["uid"], **kw)
                return self._json({"ok": True, "place": s.robot_place(b["uid"])})
            if p == "/pg/station/duplicate":
                uid = s.duplicate_station(b["uid"])
                s.frame_station(uid)
                return self._json({"ok": True, "uid": uid})
            if p == "/pg/station/swap":
                s.swap_robot(b["uid"], str(b.get("robot", "")))
                s.frame_station(b["uid"])
                return self._json({"ok": True})
            if p == "/pg/station/reset":   # back to how it was right before its last run started
                if self._not_tryout_robot(b["uid"]):
                    return self._json({"ok": False, "error": "no such station"})
                bt = self.sess.batches.get(b["uid"])
                if not bt or not bt.get("snap"):
                    return self._json({"ok": False, "error": "This robot hasn't run a task yet, so there's nothing to reset to."})
                start = (bt.get("snaps") or {}).get(b["uid"]) or bt["snap"]
                if bt.get("scene0"):     # what its runs moved, anywhere in the lab, unless moved since
                    token = f"{bt['id']}:{b['uid']}"
                    owners = {o for o in (bt.get("changed") or {}).get(b["uid"], set()) if s.touched.get(o) == token}
                    err = s.undo_run(b["uid"], bt["scene0"], start, owners)
                else:
                    err = s.reset_station(start)
                if err:
                    return self._json({"ok": False, "error": err})
                return self._json({"ok": True})
            if p == "/pg/station/remove":
                s.remove_station(b["uid"])
                self.runners.pop(b["uid"], None)
                return self._json({"ok": True})
            if p == "/pg/station/remove_copies":   # the copies a Run task N times made, all at once
                if self._not_tryout_robot(b["uid"]):
                    return self._json({"ok": False, "error": "no such station"})
                bt = self.sess.batches.get(b["uid"])
                if not bt or not bt.get("finished"):
                    return self._json({"ok": False, "error": "The runs are still going."})
                home = bt.get("home", b["uid"])
                gone = [u for u in bt.get("copies") or [] if s.station(u) is not None]
                if gone:
                    s.remove_stations(gone)
                for u in gone:
                    self.runners.pop(u, None)
                    self.sess.batches.pop(u, None)
                bt["copies"] = []
                if s.station(home) is not None:
                    s.active_station = home
                    s.frame_station(home)
                return self._json({"ok": True, "removed": len(gone), "active": s.active_station})
            if p == "/pg/session/share":   # the share link: on (a new random token) or off
                if not (SAVE.enabled() and self.sess.db_id and SAVE.WEBSITE_URL):
                    return self._err("sharing needs a signed-in account's lab", 400)
                tok = secrets.token_urlsafe(16) if b.get("on") else None
                SAVE.save_session(*_snapshot(self.sess))
                SAVE.set_session_share(self.sess.db_id, tok)
                self.sess.share_token = tok
                return self._json({"ok": True, **self._share_info()})
            if p == "/pg/station/share":   # a link to one robot: others get their own locked copy to run it
                if PUBLIC and not (SAVE.enabled() and SAVE.WEBSITE_URL):
                    return self._json({"ok": False, "error": "sharing needs a signed-in account's lab"})
                tok = share_robot(self.sess, str(b.get("uid", "")))
                link = f"{SAVE.WEBSITE_URL}/robot/{tok}" if SAVE.enabled() and SAVE.WEBSITE_URL \
                    else f"http://{self.headers.get('Host') or 'localhost:8780'}/?robot={tok}"
                return self._json({"ok": True, "link": link})
            if p == "/pg/run_video/make":   # make a past run's video now (runs from before videos were made)
                uid, run_id = str(b.get("uid", "")), str(b.get("run", ""))
                e = next((x for x in self.sess.history.get(uid, []) if x.get("run_id") == run_id), None)
                if e is None:
                    return self._err("no such run", 404)
                if e.get("video") in ("making", "ready"):
                    return self._json({"ok": True, "video": e["video"]})
                if not self.sess.make_video(uid, e):
                    return self._err("this run's video can't be made: its robot is gone or it saved no replay", 400)
                return self._json({"ok": True, "video": "making"})
            if p == "/pg/drafts":      # typed-but-unsent tasks and chosen models, kept with the session
                tasks, models = b.get("tasks") or {}, b.get("models") or {}
                self.sess.unsent = {str(k): {"task": str(tasks.get(k, ""))[:8000], "model": str(models.get(k, ""))[:80]}
                                    for k in set(tasks) | set(models) if re.match(r"^st\d{1,3}$", str(k))}
                return self._json({"ok": True})
            if p == "/pg/settings":
                if s.scene_mode != "free":
                    return self._json({"ok": False, "error": "scene settings are for free play"})
                with QUEUE_LOCK:
                    waiting = any(q["session"] == self.sess.id for q in QUEUE)
                if self._busy() or waiting:
                    return self._json({"ok": False, "error": "A robot is working on a task. Stop it first to change the scene settings."})
                try:
                    cfg = ST.clean(b.get("settings"))
                except ValueError as e:
                    return self._json({"ok": False, "error": str(e)})
                try:
                    s.apply_settings(cfg)
                except Exception as e:  # noqa: BLE001    MuJoCo's own words on a combination it refuses
                    return self._json({"ok": False, "error": f"MuJoCo could not use these settings: {e}"})
                for b2 in self.sess.batches.values():       # an old batch's start no longer exists
                    b2["finished"] = True
                return self._json({"ok": True, **self._settings_info()})
            if p == "/pg/session/rename":
                name = str(b.get("name", "")).strip()[:60]
                if name:
                    self.sess.name = name
                return self._json({"ok": True, "name": self.sess.name})
            if p == "/pg/station/rename":
                s.rename_station(b["uid"], b.get("name", ""))
                return self._json({"ok": True})
            if p == "/pg/place":
                spot = b.get("spot") or s.probe(b["item"], float(b["u"]), float(b["v"]), float(b.get("yaw", 0.0)))
                s.clear_ghost()
                if not spot.get("valid"):
                    return self._json({"ok": False, "error": spot.get("reason") or "can't go there"})
                uid = s.add(b["item"], spot["pos"], float(b.get("yaw", 0.0)), check=True)
                s.selected = uid
                return self._json({"ok": True, "uid": uid, "spot": spot, "scene3d": self._scene3d()})
            if p == "/pg/move":
                spot = s.probe(s.find(b["uid"]).item, float(b["u"]), float(b["v"]), float(b.get("yaw", 0.0)), b["uid"])
                s.clear_ghost()
                if not spot.get("valid"):
                    return self._json({"ok": False, "error": spot.get("reason") or "can't go there"})
                s.move(b["uid"], spot["pos"], float(b.get("yaw", 0.0)) if "yaw" in b else None)
                return self._json({"ok": True, "spot": spot})
            if p == "/pg/rotate":        # a turn about the vertical (the R key)
                if s.find(b["uid"]) is None:
                    return self._err("no such object", 404)
                s.orient(b["uid"], axis="z", degrees=float(b.get("degrees", 90)))
                return self._json({"ok": True})
            if p == "/pg/translate":     # move: the middle to x, y (m), the bottom lift (m) above what's under it
                if s.find(b["uid"]) is None:
                    return self._err("no such object", 404)
                s.translate(b["uid"], **{k: float(b[k]) for k in ("x", "y", "lift") if b.get(k) is not None})
                return self._json({"ok": True})
            if p == "/pg/orient":        # rotate: to angles about X, Y, Z, or by some degrees about one
                if s.find(b["uid"]) is None:
                    return self._err("no such object", 404)
                if b.get("euler") is not None:
                    e = [float(v) for v in b["euler"]][:3]
                    if len(e) != 3:
                        return self._err("euler takes three angles")
                    s.orient(b["uid"], euler=e)
                else:
                    if b.get("axis") not in ("x", "y", "z"):
                        return self._err("axis is x, y or z")
                    s.orient(b["uid"], axis=b["axis"], degrees=float(b.get("degrees", 0)))
                return self._json({"ok": True})
            if p == "/pg/remove":
                s.remove(b["uid"])
                return self._json({"ok": True})
            if p == "/pg/remove_many":     # the objects a box drawn over the scene took in
                n = s.remove_many([str(u) for u in b.get("uids") or []])
                return self._json({"ok": True, "removed": n})
            if p == "/pg/selection":       # duplicate or delete a box's stations and objects
                r = s.edit_selection(str(b.get("action", "")), [str(u) for u in b.get("uids") or []],
                                     [str(u) for u in b.get("stations") or []])
                if b.get("action") == "delete":
                    for u in r["stations"]:
                        self.runners.pop(u, None)
                elif r["stations"]:
                    s.frame_station(r["stations"][-1])
                return self._json({"ok": True, **r})
            if p == "/pg/duplicate_many":  # copies of them, beside them
                uids = s.duplicate_many([str(u) for u in b.get("uids") or []])
                return self._json({"ok": True, "uids": uids})
            if p == "/pg/clear":
                s.clear()
                return self._json({"ok": True})
            if p == "/pg/mode":
                if PUBLIC and b.get("mode") == "wetlab":
                    return self._json({"ok": False, "error": "this site runs free play only"})
                if self._busy():
                    return self._json({"ok": False, "error": "stop the run first"})
                if b.get("mode") == "wetlab":
                    s.set_wetlab(b.get("task") or s.wetlab_task or WL.ORDER[0])
                else:
                    s.set_free()
                self.sess.forget_undo()
                s._glide = None
                self._camera_preset("home")
                return self._json({"ok": True})
            if p == "/pg/wetlab/task":
                if self._busy():
                    return self._json({"ok": False, "error": "stop the run first"})
                s.set_wetlab(b["task"])
                return self._json({"ok": True})
            if p == "/pg/wetlab/run":
                if s.scene_mode != "wetlab":
                    return self._json({"ok": False, "error": "switch to Wet Lab first"})
                ids = list(WL.ORDER) if b.get("all") else [s.wetlab_task]
                try:
                    self.wetbench.start(b.get("model", "claude"), ids, float(b.get("time_limit", WL.TIME_LIMIT)))
                except RuntimeError as e:
                    return self._json({"ok": False, "error": str(e)})
                return self._json({"ok": True})
            if p == "/pg/wetlab/stop":
                self.wetbench.stop()
                return self._json({"ok": True})
            if p == "/pg/play":
                task = (b.get("task") or "").strip()
                if s.scene_mode == "wetlab" and task:
                    return self._json({"ok": False, "error": "in Wet Lab mode, use Run this task"})
                if task:
                    uid = b.get("station") or s.active_station
                    station = s.station(uid)
                    if station is None or self._not_tryout_robot(uid):
                        return self._json({"ok": False, "error": "no such station"})
                    runner = self.station_runner(uid)
                    if runner.active() or _queue_position(self.sess.id, uid):
                        return self._json({"ok": False, "error": f"{station.name} is already running a task"})
                    if station.free:           # a benchmark's scene as a free station: your own task
                        pass
                    elif station.libero:       # LIBERO's own words for its task, never edited
                        task = LB.task(station.task).language
                    elif station.wetrobo and station.task:
                        task = WR.task(station.task).language
                    self.sess.forget_undo()       # going back now would take back the robot's work too
                    model = b.get("model", "claude")
                    mdl = next((m for m in MODELS if m["id"] == model), None)
                    if PUBLIC and (mdl is None or mdl["agent"] not in _site_agents()):
                        return self._json({"ok": False, "error": "this site doesn't run that model"})
                    if mdl is not None and not _usable(mdl):
                        prov = ACCT.PROVIDERS[ACCT.AGENT_PROVIDER[mdl["agent"]]]["label"]
                        return self._json({"ok": False, "error": f"Connect your {prov} API key in Settings to run {mdl['label']}."})
                    # The owner's time limit (General settings), in minutes.
                    limit = ACCT.run_minutes() * 60.0
                    try:
                        repeat = max(1, min(30, int(b.get("repeat", 1))))
                    except (TypeError, ValueError):
                        repeat = 1
                    s.selected = None
                    if station.wetrobo and station.task and not station.free:
                        err = s.wetrobo_run_start(uid)
                        if err:
                            return self._json({"ok": False, "error": err})
                    # Run task N times: exact copies of this station, side by side in free floor
                    # space, run at the same time (as many as may run at once); every run starts
                    # from its station as it is now, and a station that finishes takes the next run.
                    copies, note = [], ""
                    want = min(repeat, MAX_ACTIVE if PUBLIC else LOCAL_PARALLEL) - 1
                    if want > 0:
                        with QUEUE_LOCK:
                            waiting = any(q["session"] == self.sess.id for q in QUEUE)
                        if self._busy() or waiting:
                            note = "Other robots are working, so these runs go one after another on this robot."
                        else:
                            try:
                                copies, why = s.copy_station(uid, want)
                            except RobotError as e:
                                copies, why = [], str(e)
                            if len(copies) < want:
                                note = (f"Only {len(copies) + 1} side by side: {why}. " if why else "") + \
                                       "The other runs go one after another."
                    s.play()
                    stations = [uid] + copies
                    bt = {"id": secrets.token_hex(4), "total": repeat, "results": [], "task": task[:4000],
                          "model": model, "limit": limit, "home": uid, "stations": stations, "copies": copies,
                          "snaps": {u: s.station_snapshot(u) for u in stations}, "started": 0, "running": {},
                          "note": note}
                    bt["snap"] = bt["snaps"][uid]
                    bt["scene0"] = s.scene_snapshot()     # the whole lab, for Reset to take back what the runs moved
                    if station.libero and not station.free:
                        # each run starts from the next of LIBERO's official layouts: 1, 2, 3...
                        n = LB.task(station.task).n_setups
                        bt["setup0"] = station.setup
                        bt["setups"] = n
                        for u in copies:
                            s.station(u).setup = station.setup
                        station.setup = (station.setup + repeat) % n
                    for u in stations:
                        self.sess.batches[u] = bt
                        if u != uid:
                            self.sess.unsent.pop(u, None)
                    for u in stations:
                        self.sess._queue_batch_run(u, bt)
                    if copies:
                        s.frame_lab()
                    pos = _queue_position(self.sess.id, uid)
                    return self._json({"ok": True, "run": self.station_runner(uid).status() if pos is None
                                       else {"active": False, "queued": pos}})
                s.play()
                return self._json({"ok": True})
            if p == "/pg/pause":
                with QUEUE_LOCK:
                    waiting = any(q["session"] == self.sess.id for q in QUEUE)
                if self._busy() or waiting:
                    return self._json({"ok": False, "error": "A robot is working on a task. Stop it first to pause the world."})
                s.pause()
                return self._json({"ok": True})
            if p == "/pg/stop":
                if b.get("station") and b.get("after_this"):     # let the runs going finish, start no more
                    bt = self.sess.batches.get(b["station"])
                    if bt and not bt.get("finished"):
                        bt["stop_after"] = True
                        mine = set(bt.get("stations") or [])
                        with QUEUE_LOCK:      # copies still waiting for a turn don't start
                            gone = [q["station"] for q in QUEUE if q["session"] == self.sess.id and q["station"] in mine]
                            QUEUE[:] = [q for q in QUEUE if not (q["session"] == self.sess.id and q["station"] in mine)]
                        for u in gone:
                            bt["running"].pop(u, None)
                        if not bt["running"]:
                            bt["finished"] = True
                    return self._json({"ok": True})
                if b.get("station"):          # one station's run (and the rest of its batch, on every copy)
                    bt = self.sess.batches.get(b["station"])
                    if bt and not bt.get("finished"):
                        self.sess.drop_batch(bt)
                    with QUEUE_LOCK:
                        QUEUE[:] = [q for q in QUEUE if not (q["session"] == self.sess.id and q["station"] == b["station"])]
                    r = self.runners.get(b["station"])
                    if r:
                        r.stop()
                    return self._json({"ok": True})
                self.sess.stop()
                return self._json({"ok": True})
            if p == "/pg/reset":
                if self._busy():
                    return self._json({"ok": False, "error": "stop the run first"})
                was = s.paused
                s.reset()
                if was:
                    s.pause()
                else:
                    s.play()
                return self._json({"ok": True})
            return self._err("not found", 404)
        except RobotError as e:
            return self._json({"ok": False, "error": str(e)})
        except (KeyError, ValueError, TypeError) as e:
            return self._err(f"bad request: {e}")

    def _new_session(self):
        """A new session for this browser: blank, or a copy of another session's lab (its
        stations and objects; never its tasks or runs)."""
        b = self._body()
        me = self._browser()
        if not me:
            return self._err("no browser id", 400)
        layout = None
        if b.get("from"):
            src = get_session(b["from"])
            if src is None:
                return self._json({"ok": False, "error": "that session has closed"})
            if src.tryout:
                return self._json({"ok": False, "error": "a robot shared with you can't be copied"})
            layout = src.layout()
        elif isinstance(b.get("layout"), dict):
            layout = {k: v for k, v in b["layout"].items() if k != "tryout"}  # copied from a lab elsewhere (its page fetched /pg/layout)
        name = None
        if layout and layout.get("name"):
            name = f"{str(layout['name'])[:48]} (copy)"
        try:
            sess = new_session(me, name, layout)
        except RobotError as e:
            return self._json({"ok": False, "error": str(e)})
        except (KeyError, ValueError, TypeError, IndexError) as e:
            return self._json({"ok": False, "error": f"couldn't copy that lab: {e}"})
        return self._json({"ok": True, "session": sess.summary()})

    def _open_robot(self):
        """A robot share link, opened here: this browser's (account's) own locked copy of it."""
        b = self._body()
        me = self._browser()
        if not me:
            return self._err("no browser id", 400)
        try:
            sess = open_robot_share(str(b.get("token", "")), me)
        except RobotError as e:
            return self._json({"ok": False, "error": str(e)})
        except Exception as e:  # noqa: BLE001
            print("could not open a shared robot:", e)
            return self._json({"ok": False, "error": "couldn't open that robot"})
        if sess is None:
            return self._json({"ok": False, "error": "This link doesn't work. Ask for a new one."})
        return self._json({"ok": True, "id": sess.id})

    def _open_older(self):
        """Open one of the account's older saved sessions (not opened at the lab's start)."""
        b = self._body()
        db = str(b.get("db", ""))
        if not (SAVE.enabled() and re.match(r"^[0-9a-f-]{36}$", db)):
            return self._json({"ok": False, "error": "no such session"})
        if db not in _LOADING and not any(x is not None and x.db_id == db for x in SESSIONS.values()):
            try:
                row = next((r for r in SAVE.list_sessions(50) if r["session_id"] == db), None)
            except Exception:  # noqa: BLE001
                row = None
            if row and _saved_recently(row):
                return self._json({"ok": False, "error": "that session is still open in another tab; "
                                                         "close it there first, or try again in a minute or two"})
        try:
            sess = open_saved(db)
        except RobotError as e:
            return self._json({"ok": False, "error": str(e)})
        except Exception as e:  # noqa: BLE001
            print("could not open a saved session:", e)
            return self._json({"ok": False, "error": "couldn't open that session"})
        if sess is None:
            return self._json({"ok": False, "error": "no such session"})
        try:
            SAVE.opened(db)
        except Exception:  # noqa: BLE001
            pass
        _OLDER["t"] = 0.0
        return self._json({"ok": True, "id": sess.id})

    def _delete_session(self):
        """Delete one of this browser's sessions: its world closes here and, in a signed-in
        account's lab, its saved copy is hidden on the website (deleted_at, as the website's own
        delete does). Not while one of its robots is working."""
        b = self._body()
        me = self._browser()
        sess = get_session(str(b.get("id", "")))
        if sess is None or not me or sess.owner != me:
            return self._json({"ok": False, "error": "no such session"})
        if sess.active():
            return self._json({"ok": False, "error": "A robot in this session is working on a task. Stop it first."})
        with SESSIONS_LOCK:
            SESSIONS.pop(sess.id, None)
        if SAVE.enabled() and sess.db_id:
            try:
                SAVE.delete_session(sess.db_id)
            except Exception as e:  # noqa: BLE001
                print("could not delete a saved session:", e)
        sess.stop()
        sess.sim.stop_threads()
        return self._json({"ok": True})

    def _camera_preset(self, name):
        s = self.sim
        free = s.scene_mode == "free"
        st = s.station() if free else None
        import math
        yaw = math.degrees(st.yaw) if st else 0.0
        if name == "lab" and free:
            return s.frame_lab()
        if name == "top":
            cx, cy = st.pos if st else (0.0, 0.0)
            s._set_view({"lookat": [cx, cy, 0.9], "distance": 2.6, "azimuth": (180.0 + yaw) % 360,
                         "elevation": -89.0}, free)
        elif name == "robot":
            bp = s.d.xpos[s.arm_of(s.active_station if free else None).base_body]
            c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            s._set_view({"lookat": [bp[0] + 0.35 * c, bp[1] + 0.35 * sn, bp[2] + 0.1], "distance": 1.6,
                         "azimuth": (160.0 + yaw) % 360, "elevation": -30.0}, free)
        elif free:
            s.frame_station()
        else:
            s._set_view({"lookat": [0.0, 0.0, 0.85], "distance": 2.8, "azimuth": 145.0, "elevation": -28.0}, False)


class RobotAPIHandler(RA.RobotAPIMixin, PGHandler):
    """The robot API listener: the robot's commands, readings and the agent's two cameras, for
    the station a run token opens. Shares the app's state (PGHandler's class attributes)."""


_T0 = float(os.environ.get("WETLAB_T_FN") or 0) or time.time()   # the hosted function's start, else this process's


def startup_log(what: str):
    """How long startup has taken so far (hosted: since the Modal function began), in the log."""
    print(f"startup: {what} {time.time() - _T0:.1f} s", flush=True)


def main(argv=None):
    startup_log("code loaded")
    ap = argparse.ArgumentParser(description="MuJoCo Playground")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--public", action="store_true",
                    help="the public site: free play only, every run on the lab owner's own API key, "
                         "at most --max-active at once, agents in cloud sandboxes (--launcher)")
    ap.add_argument("--front", action="store_true",
                    help="the public site's front: hands each visitor their own lab, lists live and past runs")
    ap.add_argument("--run-minutes", type=float, default=5.0)
    ap.add_argument("--idle-minutes", type=float, default=5.0,
                    help="a hosted lab shuts down after this long with no clicks, typing or scrolling from its owner and nothing running")
    ap.add_argument("--max-active", type=int, default=15)
    ap.add_argument("--launcher", default="local", help="where agents run (wetlabsim.launchers)")
    ap.add_argument("--agent-robot-url", default="",
                    help="the robot API's address as agents elsewhere reach it (a public tunnel)")
    ap.add_argument("--model-proxy-port", type=int, default=0,
                    help="serve the model proxy (agents' Anthropic calls, with run tokens) on this port")
    ap.add_argument("--robot-port", type=int, default=8781,
                    help="the robot API, the only door agents get (0: none; agents then use the app's URL)")
    ap.add_argument("--runs", default="runs/playground")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    global PUBLIC, MAX_ACTIVE, RUN_LAUNCHER, AGENT_ROBOT_URL, FREE_TIME_LIMIT, FRONT, MODEL_PROXY
    FRONT = args.front
    PUBLIC, MAX_ACTIVE, RUN_LAUNCHER, AGENT_ROBOT_URL = args.public, args.max_active, args.launcher, args.agent_robot_url
    SG.WHERE = RUN_LAUNCHER       # Describe a scene asks Codex there for a ChatGPT sign-in
    if PUBLIC:
        FREE_TIME_LIMIT = args.run_minutes * 60
    runs = pathlib.Path(args.runs).resolve()
    runs.mkdir(parents=True, exist_ok=True)
    tok_file = runs / ".eval_token"
    token = os.environ.get("WETLAB_EVAL_TOKEN") or (tok_file.read_text().strip() if tok_file.exists() else "")
    if not token:
        token = secrets.token_hex(16)
        tok_file.write_text(token)
    if tok_file.exists():
        os.chmod(tok_file, 0o600)
    from .tools import fetch_libero as fetch_assets
    if fetch_assets.missing() and not PUBLIC:    # LIBERO's objects, one time (~200 MB), while free play loads
        print("Downloading LIBERO's objects in the background (one time, about 200 MB)...")
        threading.Thread(target=lambda: fetch_assets.ensure(), daemon=True).start()
    print("Loading the scene...")
    url = f"http://{args.host}:{args.port}"
    PGHandler.token, PGHandler.runs_dir = token, runs
    PGHandler.base_url = url
    # The starter session: the first browser to open the page takes it. (The front keeps one
    # too: the replay viewer draws past runs with its renderer. The idle robot log stays off a
    # shared volume; WETLAB_SESSION_DIR points it elsewhere when hosted.)
    if FRONT:     # its world is for replays only: built while it already answers (handing out containers)
        threading.Thread(target=lambda: new_session("", "Untitled lab", default=True), daemon=True).start()
    else:
        LABS.stage("Opening your sessions")
        if not (_load_saved() if SAVE.enabled() else 0):
            new_session("", "Untitled lab", default=True)
        startup_log("sessions loaded")
    srv = ThreadingHTTPServer((args.host, args.port), PGHandler)
    srv.daemon_threads = True

    def _queue_loop():               # start waiting runs as running ones finish
        while True:
            time.sleep(2)
            if QUEUE:
                _start_queued()
    threading.Thread(target=_queue_loop, daemon=True, name="run-queue").start()
    threading.Thread(target=_warm_loop, daemon=True, name="warm-3d").start()
    if LABS.shared():
        def live_runs():
            out = []
            for sess in [x for x in list(SESSIONS.values()) if x is not None]:
                for uid, r in list(sess.runners.items()):
                    st = r.status()
                    if st.get("active"):
                        out.append({"station": uid, "task": st.get("task", "")[:200],
                                    "model": (st.get("model") or {}).get("label", ""), "started": st.get("started"),
                                    "session": sess.id, "session_name": sess.name,
                                    "stations": len(sess.sim.stations),
                                    "share": f"{SAVE.WEBSITE_URL}/s/{sess.share_token}" if sess.share_token and SAVE.WEBSITE_URL else ""})
            return out
        LABS.start_reporting(live_runs, args.idle_minutes,
                             lambda: bool(QUEUE) or VIDEOS.busy() or any(r.active() for r in _all_runners())
                             or _building(),
                             before_exit=lambda: AUTOSAVE and AUTOSAVE.tick())
    if args.robot_port:
        global ROBOT_API_URL
        rsrv = ThreadingHTTPServer((args.host, args.robot_port), RobotAPIHandler)
        rsrv.daemon_threads = True
        threading.Thread(target=rsrv.serve_forever, daemon=True, name="robot-api").start()
        ROBOT_API_URL = f"http://{args.host}:{args.robot_port}"
        print(f"Robot API for agents at {ROBOT_API_URL} (run tokens only)")
    if args.model_proxy_port:
        from . import model_proxy
        model_proxy.serve(args.host, args.model_proxy_port)
        MODEL_PROXY = True
        print(f"Model proxy for agents on port {args.model_proxy_port} (run tokens only)")
    print(f"MuJoCo Playground is running at {url}")
    startup_log("serving")
    if not args.no_browser:
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for sess in [x for x in list(SESSIONS.values()) if x is not None]:
            sess.stop()
            sess.sim.stop_threads()


if __name__ == "__main__":
    main()
