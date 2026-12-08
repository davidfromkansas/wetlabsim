"""The Devin ACP bridge answers every request and gives up on a silent Devin."""
import json
import os
import pathlib
import subprocess
import sys

BRIDGE = pathlib.Path(__file__).resolve().parents[1] / "wetlabsim" / "devin_acp.py"

FAKE = r'''#!{py}
import json, sys, time
def out(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    m = json.loads(line)
    if m.get("method") == "initialize":
        out({{"jsonrpc": "2.0", "id": m["id"], "result": {{}}}})
    elif m.get("method") == "session/new":
        out({{"jsonrpc": "2.0", "id": m["id"], "result": {{"sessionId": "s1"}}}})
    elif m.get("method") == "session/prompt":
        prompt_id = m["id"]
        out({{"jsonrpc": "2.0", "id": 99, "method": "terminal/create", "params": {{}}}})
    elif m.get("id") == 99:
        sys.stderr.write("got reply\n")
        if "{mode}" == "answer":
            out({{"jsonrpc": "2.0", "id": prompt_id, "result": {{"stopReason": "end_turn"}}}})
        elif "{mode}".startswith("think"):
            # a thought that pauses mid-block, as Devin's do (no keepalive while it pauses)
            out({{"jsonrpc": "2.0", "method": "session/update", "params": {{"sessionId": "s1",
                 "update": {{"sessionUpdate": "agent_thought_chunk", "content": {{"type": "text", "text": "Hmm"}}}}}}}})
            if "{mode}" == "think":
                time.sleep(6)
                out({{"jsonrpc": "2.0", "method": "_cognition.ai/thinking_complete",
                     "params": {{"sessionId": "s1", "blockIndex": 0, "durationMs": 6000}}}})
                out({{"jsonrpc": "2.0", "id": prompt_id, "result": {{"stopReason": "end_turn"}}}})
        # "hang" / "thinkhang": say nothing more until cancelled
    elif m.get("method") == "session/cancel":
        out({{"jsonrpc": "2.0", "id": prompt_id, "result": {{"stopReason": "cancelled"}}}})
'''


def _run(tmp_path, mode, *extra):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "devin"
    fake.write_text(FAKE.format(py=sys.executable, mode=mode))
    fake.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    raw = tmp_path / "raw.jsonl"
    p = subprocess.run([sys.executable, str(BRIDGE), str(tmp_path), "hi", "--raw-log", str(raw), *extra],
                       env=env, capture_output=True, text=True, timeout=60)
    events = [json.loads(l) for l in p.stdout.splitlines()]
    return p.returncode, events, [json.loads(l) for l in raw.read_text().splitlines()]


def test_unknown_request_gets_an_error_reply(tmp_path):
    code, events, raw = _run(tmp_path, "answer")
    assert code == 0
    assert events[-1] == {"type": "_devin_acp", "kind": "end", "stop_reason": "end_turn"}
    replies = [json.loads(r["msg"]) for r in raw if r["dir"] == "out"]
    assert any(r.get("id") == 99 and r["error"]["code"] == -32601 for r in replies)


def test_silent_devin_is_cancelled_and_fails(tmp_path):
    code, events, _ = _run(tmp_path, "hang", "--idle-timeout", "3")
    assert code == 1
    assert any("sent nothing over ACP" in e.get("text", "") for e in events)
    assert events[-1]["stop_reason"] == "cancelled"


def test_long_pause_mid_thought_is_waited_on(tmp_path):
    code, events, _ = _run(tmp_path, "think", "--idle-timeout", "3", "--thinking-timeout", "30")
    assert code == 0
    assert {"type": "_devin_acp", "kind": "thinks", "text": "Hmm"} in events
    assert events[-1]["stop_reason"] == "end_turn"


def test_thought_that_never_ends_is_cancelled_at_thinking_timeout(tmp_path):
    code, events, _ = _run(tmp_path, "thinkhang", "--idle-timeout", "2", "--thinking-timeout", "5")
    assert code == 1
    assert any("for 5 s mid-thought" in e.get("text", "") for e in events)
    assert events[-1]["stop_reason"] == "cancelled"


# ------------------------------------------------------------------ Antigravity (Gemini)
AGY = r'''#!{py}
import json, os, sys, urllib.request
def out(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
home = sys.argv[sys.argv.index("--gemini-dir") + 1]
seen = {{"argv": sys.argv[1:], "settings": json.load(open(os.path.join(home, "antigravity-cli", "settings.json"))),
        "key": os.environ.get("GEMINI_API_KEY"), "base": os.environ.get("GOOGLE_GEMINI_BASE_URL", "")}}
def relay(tools):
    req = urllib.request.Request(seen["base"] + "/v1beta/models/x:generateContent", method="POST",
                                 data=json.dumps({{"contents": [], "tools": tools}}).encode(),
                                 headers={{"x-goog-api-key": "relay"}})
    try:
        return urllib.request.urlopen(req, timeout=5).status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0
answers, n = {{}}, 0
def ask(name, raw):
    global n
    n += 1
    out({{"jsonrpc": "2.0", "id": str(n), "method": "session/request_permission", "params": {{"sessionId": "s1",
         "toolCall": {{"toolCallId": f"t{{n}}", "name": name, "title": name, "rawInput": raw}},
         "options": [{{"optionId": "allow", "kind": "allow_once"}}, {{"optionId": "deny", "kind": "reject_once"}}]}}}})
    answers[name + json.dumps(raw)] = json.loads(sys.stdin.readline())["result"]["outcome"]["optionId"]
for line in sys.stdin:
    m = json.loads(line)
    if m.get("method") == "initialize":
        out({{"jsonrpc": "2.0", "id": m["id"], "result": {{}}}})
    elif m.get("method") == "session/new":
        seen["mcp"] = m["params"]["mcpServers"]
        out({{"jsonrpc": "2.0", "id": m["id"], "result": {{"sessionId": "s1"}}}})
    elif m.get("method") == "session/set_model":
        seen["model"] = m["params"]["modelId"]
        out({{"jsonrpc": "2.0", "id": m["id"], "result": {{}}}})
    elif m.get("method") == "session/prompt":
        ws = m["params"]["prompt"] and os.getcwd()
        ask("run_command", {{"CommandLine": "python3 pick.py"}})
        ask("read_file", {{"Path": os.path.join(ws, "SITE.md")}})
        ask("read_file", {{"Path": "/etc/passwd"}})
        ask("read_file", {{"Path": os.path.join(home, "antigravity-cli", "settings.json")}})
        brain = os.path.join(home, "antigravity-cli", "brain", "c1", ".system_generated", "steps", "5")
        ask("read_file", {{"Path": os.path.join(brain, "media_0.png")}})
        ask("read_file", {{"Path": os.path.relpath(os.path.join(brain, "media_1.png"), ws)}})
        ask("read_file", {{"Path": os.path.join(brain, "notes.md")}})
        ask("read_file", {{"Path": os.path.join(brain, "media_2.png"), "Also": "/etc/passwd"}})
        ask("read_file", {{"Path": os.path.join(brain, "..", "..", "..", "..", "..", "settings.json.png")}})
        ask("write_file", {{"Path": os.path.join(ws, "view_cabinet.py"), "Content": "from PIL import Image\nc = (a + b)/2\nImage.open('/tmp/x.png').save('/w/y.png')\n"}})
        ask("edit_file", {{"Path": "grab.py", "Target": "x/2", "Replacement": "x/3"}})
        ask("write_file", {{"Path": "../escape.py", "Content": "print(1)"}})
        ask("write_file", {{"Path": "/etc/cron.d/x", "Content": "print(1)"}})
        ask("mcp_wetlab_look", {{"camera": "overhead"}})
        ask("read_url", {{"Url": "https://example.com"}})
        ask("invoke_subagent", {{"Prompt": "x"}})
        seen["answers"] = answers
        seen["web"] = relay([{{"googleSearch": {{}}}}])
        if os.environ.get("FAKE_CALL"):     # one ordinary Gemini call (only where a stand-in proxy answers)
            seen["call"] = relay([])
        out({{"jsonrpc": "2.0", "method": "session/update", "params": {{"sessionId": "s1", "update": {{
              "sessionUpdate": "tool_call", "toolCallId": "t9", "name": "run_command", "status": "completed",
              "rawInput": {{"CommandLine": "echo hi"}}}}}}}})
        out({{"jsonrpc": "2.0", "method": "session/update", "params": {{"sessionId": "s1", "update": {{
              "sessionUpdate": "agent_message_chunk", "content": {{"type": "text", "text": json.dumps(seen)}}}}}}}})
        out({{"jsonrpc": "2.0", "id": m["id"], "result": {{"stopReason": "end_turn",
              "usage": {{"inputTokens": 1000, "outputTokens": 50, "thoughtTokens": 20, "cachedReadTokens": 400}}}}}})
'''


def _run_agy(tmp_path, env_extra):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "antigravity"
    fake.write_text(AGY.format(py=sys.executable))
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL")}
    env.update(PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}", **env_extra)
    ws = tmp_path / "ws"
    ws.mkdir()
    p = subprocess.run([sys.executable, str(BRIDGE), str(ws), "hi", "--cli", "antigravity", "--model",
                        "gemini-4-carbon-high", "--mcp", '[{"name": "wetlab", "command": "python3", "args": [], "env": []}]'],
                       env=env, capture_output=True, text=True, timeout=60, cwd=ws)
    return p.returncode, [json.loads(l) for l in p.stdout.splitlines()]


def test_antigravity_runs_locked_down_on_a_relay(tmp_path):
    """No model proxy in front (a run on this computer): the bridge's own relay holds the key, and
    Antigravity gets only a stand-in. Every tool asks; only workspace files, commands and the
    robot's MCP tools are allowed. Its settings folder is its own, and off limits."""
    code, events = _run_agy(tmp_path, {"GEMINI_API_KEY": "AIza-OWNER"})
    assert code == 0
    seen = json.loads(next(e["text"] for e in events if e.get("kind") == "says" and e["text"].startswith("{")))
    assert seen["model"] == "gemini-4-carbon-high"
    assert seen["settings"] == {"modelProvider": "gemini", "toolPermission": "strict", "agentMode": "",
                                "allowNonWorkspaceAccess": False}
    assert "--disable-telemetry" in seen["argv"] and seen["mcp"][0]["name"] == "wetlab"
    assert seen["key"] == "relay" and seen["base"].startswith("http://127.0.0.1:")
    def what(k):
        for w in ("view_cabinet", "grab.py", "escape", "cron", "media_0", "media_1", "media_2", "notes.md", "settings.json.png", "/etc"):
            if w in k:
                return w
        return "home" if "antigravity-cli" in k else ""
    ans = {k.split("{")[0] + what(k): v for k, v in seen["answers"].items()}
    # Camera pictures Antigravity saved in its own folder may be read back (absolute or relative
    # path); nothing else there, and not with another path outside the workspace.
    assert ans == {"run_command": "allow", "read_file": "allow", "read_file/etc": "deny", "read_filehome": "deny",
                   "read_filemedia_0": "allow", "read_filemedia_1": "allow", "read_filenotes.md": "deny",
                   "read_filemedia_2": "deny", "read_filesettings.json.png": "deny",
                   "write_fileview_cabinet": "allow", "edit_filegrab.py": "allow", "write_fileescape": "deny",
                   "write_filecron": "deny",
                   "mcp_wetlab_look": "allow", "read_url": "deny", "invoke_subagent": "deny"}
    assert seen["web"] == 403                       # Google Search through the relay: refused
    tool = next(e for e in events if e.get("kind") == "tool")
    assert tool["name"] == "run_command" and tool["input"] == {"CommandLine": "echo hi"}
    usage = next(e for e in events if e.get("kind") == "usage")
    assert usage == {"type": "_devin_acp", "kind": "usage", "model": "gemini-4-carbon-high",
                     "input_tokens": 1000, "output_tokens": 70, "cached_tokens": 400}


def test_antigravity_behind_the_model_proxy_goes_through_the_relay(tmp_path):
    """On the hosted site the relay sits in front of the model proxy: it passes each call on with
    the run token, and counts each answer's tokens as it comes (the run tag's live count)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    got = []

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            got.append((self.path, self.headers.get("x-goog-api-key")))
            body = json.dumps({"usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 9,
                                                 "thoughtsTokenCount": 3, "cachedContentTokenCount": 100}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        code, events = _run_agy(tmp_path, {"GEMINI_API_KEY": "run-token", "FAKE_CALL": "1",
                                           "GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{srv.server_address[1]}/gemini"})
    finally:
        srv.shutdown()
    assert code == 0
    seen = json.loads(next(e["text"] for e in events if e.get("kind") == "says" and e["text"].startswith("{")))
    assert seen["key"] == "relay" and seen["base"].startswith("http://127.0.0.1:") and seen["call"] == 200
    assert seen["web"] == 403
    assert got == [("/gemini/v1beta/models/x:generateContent", "run-token")]
    usage = [e for e in events if e.get("kind") == "usage"]
    # The relay's count came first, while Antigravity was still working; then its own totals.
    assert (usage[0]["input_tokens"], usage[0]["output_tokens"], usage[0]["cached_tokens"]) == (300, 12, 100)
    assert (usage[-1]["input_tokens"], usage[-1]["output_tokens"], usage[-1]["cached_tokens"]) == (1000, 70, 400)


def test_antigravity_without_a_key_stops(tmp_path):
    code, events = _run_agy(tmp_path, {})
    assert code == 1 and "Gemini API key" in events[0]["text"]


def test_devin_may_run_any_command_like_claude(tmp_path):
    """Devin's workspace config allows every shell command (the "exec" tool-name rule), as Claude
    Code's --allowedTools allows Bash, so neither has a shorter command list than the other."""
    from wetlabsim import run_agent as RA
    ws = tmp_path / "ws"
    ws.mkdir()
    RA.build_command("devin", "Move the cube.", "swe-2-high", ws, tmp_path, "")
    allow = json.loads((ws / ".devin" / "config.json").read_text())["permissions"]["allow"]
    assert "exec" in allow and "mcp__wetlab__*" in allow
    assert not [r for r in allow if r.startswith("Exec(")]
