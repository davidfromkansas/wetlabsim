"""Run Devin (or Google's Antigravity CLI, --cli antigravity) through its Agent Client Protocol
server so the recorder sees everything live, including its reasoning. (`devin -p` only prints
the final answer, and its --export is written at exit.)

    python -m wetlabsim.devin_acp <workspace> <prompt> [--model M] [--mcp JSON]
    python -m wetlabsim.devin_acp <workspace> - --prompt-file F [--image photo.jpg ...]
    python -m wetlabsim.devin_acp <workspace> <prompt> --cli antigravity [--model gemini-4-carbon-high]

(--prompt-file: the prompt from a file, for one too big to be a command argument; it goes to
Devin over ACP. --image: pictures sent with it, as ACP image blocks.)

Prints one JSON line per trace event on stdout:
    {"type": "_devin_acp", "kind": "thinks" | "says", "text": ...}
    {"type": "_devin_acp", "kind": "tool", "id": ..., "name": ..., "input": {...}}
    {"type": "_devin_acp", "kind": "tool_result", "id": ..., "status": ..., "text": ...}
Streamed thought and message chunks are joined, so each line is one whole thought or reply.
Permission requests are answered like print mode would (nobody is there to approve them):
anything that mentions a --deny folder or a path outside the workspace is refused, and the
rest is refused too unless Devin offers a one-time allow for a workspace-only action.
Any other request from Devin gets a JSON-RPC error, so it never waits on us. If Devin goes
quiet for --idle-timeout seconds with no tool running, the turn is cancelled and the run fails.
A thinking block Devin has started (thought chunks) but not yet closed (its own
_cognition.ai/thinking_complete) is waited on like a running tool, up to --thinking-timeout:
Devin's thoughts arrive in bursts and can pause for minutes mid-block, with no keepalive.
--raw-log saves every ACP message in both directions.

Antigravity (`antigravity acp`, Gemini on the owner's Gemini API key, GEMINI_API_KEY) runs with a
settings folder of its own for this run (--gemini-dir, outside the workspace): the key's Gemini
API, every tool asking first (toolPermission "strict", so the rules above decide each one), and
only the tools a Claude Code run gets: commands, file reads and writes, and the robot's MCP tools.
Its web search isn't a tool that asks; it's a Gemini API call with Google Search turned on, and
whoever forwards its calls refuses those (web_tools_in): the model proxy on the hosted site, or a
small relay of our own here that adds the key (Antigravity itself only holds a stand-in). The
relay runs on the hosted site too, in front of the model proxy, to count the tokens of each Gemini
reply as it comes (Antigravity only reports its totals when the turn ends).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time


# Antigravity tools a run may use (each still asks; a path outside the workspace is refused):
# what Claude Code gets with Bash, Read, Write, Edit and the robot's MCP tools.
ANTIGRAVITY_TOOLS = {"run_command", "command_status", "send_command_input", "read_file", "view_file", "list_dir",
                     "find_by_name", "grep_search", "write_file", "edit_file", "replace_file_content",
                     "multi_replace_file_content", "write_to_file", "update_steps", "finish", "wait", "wait_5_seconds"}
# What Antigravity's file tools put in a file (write_file Content, edit_file Target/Replacement):
# text, not paths.
FILE_BODY_FIELDS = ("Content", "Target", "Replacement", "ArtifactMetadata")
# Pictures Antigravity may open from its own settings folder (camera photos it saved).
PICTURE_TYPES = (".png", ".jpg", ".jpeg", ".webp")
ANTIGRAVITY_SETTINGS = {"modelProvider": "gemini", "toolPermission": "strict", "agentMode": "",
                        "allowNonWorkspaceAccess": False}
# Gemini API tools that reach the web from Google's side (Google Search, reading pages, Maps).
WEB_TOOLS = ("googleSearch", "googleSearchRetrieval", "urlContext", "googleMaps", "google_search",
             "google_search_retrieval", "url_context", "google_maps")
GEMINI_HOST = "generativelanguage.googleapis.com"


def web_tools_in(body: bytes | None) -> list[str]:
    """The web tools a Gemini API request turns on (the model searching or reading the web)."""
    try:
        req = json.loads(body or b"{}")
    except ValueError:
        return []
    tools = req.get("tools") if isinstance(req, dict) else None
    return sorted({k for t in tools or [] if isinstance(t, dict) for k in t if k in WEB_TOOLS})


def gemini_usage(body: bytes) -> dict | None:
    """The usageMetadata of a Gemini API answer (a JSON body, or the last event of a stream)."""
    objs = []
    text = body.decode("utf-8", "replace")
    for line in text.splitlines():
        if line.startswith("data:"):
            try:
                objs.append(json.loads(line[5:]))
            except ValueError:
                pass
    if not objs:
        try:
            o = json.loads(text)
            objs = o if isinstance(o, list) else [o]
        except ValueError:
            return None
    found = [o["usageMetadata"] for o in objs if isinstance(o, dict) and isinstance(o.get("usageMetadata"), dict)]
    return found[-1] if found else None


def gemini_relay(key: str, upstream: str = "", on_usage=None):
    """A relay on this computer for Antigravity's Gemini API calls: adds the key, refuses web
    tools, and hands each answer's usageMetadata to on_usage(). Forwards to Google, or to
    `upstream` (the model proxy's Gemini address). Returns (its URL, the server)."""
    import http.client
    import urllib.parse
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    up = urllib.parse.urlparse(upstream or f"https://{GEMINI_HOST}")
    base = up.path.rstrip("/")
    connect = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection

    class Relay(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _go(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else None
            web = web_tools_in(body)
            if web:
                msg = json.dumps({"error": {"code": 403, "status": "PERMISSION_DENIED",
                                            "message": "web search and web pages aren't available in this run"}}).encode()
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in ("host", "x-goog-api-key", "authorization", "content-length", "connection",
                                            "accept-encoding")}
            headers["x-goog-api-key"] = key
            conn = connect(up.netloc, timeout=600)
            conn.request(self.command, base + self.path, body=body, headers=headers)
            r = conn.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in ("transfer-encoding", "connection", "content-length", "content-encoding"):
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            got = bytearray()
            try:
                while True:
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    got += chunk
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            finally:
                conn.close()
                u = gemini_usage(bytes(got)) if on_usage and r.status == 200 else None
                if u:
                    on_usage(u)

        do_POST = do_GET = _go

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Relay)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


_emit_lock = threading.RLock()


def emit(obj):
    with _emit_lock:     # the Gemini relay's threads print too
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def _content_text(content) -> str:
    parts = []
    for c in content or []:
        inner = c.get("content") if isinstance(c, dict) else None
        if isinstance(inner, dict) and inner.get("type") == "text":
            parts.append(inner.get("text", ""))
        elif isinstance(inner, dict) and inner.get("type") == "image":
            parts.append("[image]")
    return "\n".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace")
    ap.add_argument("prompt")
    ap.add_argument("--model")
    ap.add_argument("--prompt-file", help="read the prompt from this file (the prompt argument is then ignored)")
    ap.add_argument("--image", action="append", default=[], help="a JPEG or PNG sent with the prompt")
    ap.add_argument("--mcp", default="[]", help="ACP mcpServers list as JSON")
    ap.add_argument("--deny", action="append", default=[], help="folder the agent may not touch")
    ap.add_argument("--idle-timeout", type=float, default=120,
                    help="fail if Devin sends nothing for this many seconds while no tool is running")
    ap.add_argument("--thinking-timeout", type=float, default=600,
                    help="while Devin is mid-thought (block not yet closed), fail only after this many silent seconds")
    ap.add_argument("--raw-log", help="append every ACP message here (one JSON line each)")
    ap.add_argument("--cli", choices=["devin", "antigravity"], default="devin")
    args = ap.parse_args(argv)
    agy = args.cli == "antigravity"
    workspace = os.path.realpath(args.workspace)
    deny = [os.path.realpath(d) for d in args.deny] + args.deny

    def own_picture(name: str, text: str) -> bool:
        """Antigravity reading back a picture it saved itself: it keeps each image a tool gives
        it (the robot's camera photos) under its settings folder (brain/<chat>/.system_generated/),
        then opens that file to look at it. Only a read of image files there; nothing else in
        the settings folder, which stays denied."""
        if name not in ("view_file", "read_file"):
            return False
        brain = os.path.realpath(os.path.join(home, "antigravity-cli", "brain"))
        paths = re.findall(r"[^\s\"']*antigravity-cli/brain/[^\s\"']+", text)
        if not paths:
            return False
        for p in paths:
            rp = os.path.realpath(p if os.path.isabs(p) else os.path.join(workspace, p))
            if not rp.startswith(brain + os.sep) or not rp.lower().endswith(PICTURE_TYPES):
                return False
        # Nothing else named: every other path in the request must be one of those pictures.
        rest = text
        for p in paths:
            rest = rest.replace(p, "")
        return not re.search(r"(?<![\w.])/(?:[\w.@-]+/)*[\w.@-]+|\.\./", rest)

    def allowed(tool_call: dict) -> bool:
        # Only workspace-only actions: no denied folder, no absolute path outside the workspace.
        # Antigravity: only the tools a Claude Code run has, and the robot's own MCP tools.
        if agy:
            name = tool_call.get("name") or ""
            if name not in ANTIGRAVITY_TOOLS and not name.startswith("mcp_wetlab_"):
                return False
        raw = tool_call.get("rawInput") or {}
        if agy and isinstance(raw, dict):
            # What a file tool writes (the code, the text replaced) isn't a place it touches: only
            # its Path is checked. Code that divides, "(a+b)/2", or names a file it will save
            # read as a path outside the workspace and refused every write of it.
            raw = {k: v for k, v in raw.items() if k not in FILE_BODY_FIELDS}
        text = json.dumps(raw) + " " + (tool_call.get("title") or "")
        if agy and home and own_picture(tool_call.get("name") or "", text):
            return True
        path = raw.get("Path") if agy and isinstance(raw, dict) else None
        if isinstance(path, str) and path and not os.path.isabs(path):
            # A relative path counts from the workspace, and must stay in it.
            rp = os.path.realpath(os.path.join(workspace, path))
            if not (rp == workspace or rp.startswith(workspace + os.sep)):
                return False
        if any(d in text for d in deny):
            return False
        for p in re.findall(r"(?<![\w.])/(?:[\w.@-]+/)*[\w.@-]+", text):
            rp = os.path.realpath(p)
            if not (rp == workspace or rp.startswith(workspace + os.sep)):
                return False
        return True

    env, home, relay = None, None, None
    # The running token count (input with its cached part, output, cached), shown on the run's tag.
    spent = {"total": [0, 0, 0], "last": None, "model": ""}

    def gemini_spent(u: dict):
        """One Gemini answer's usageMetadata, from the relay: add it to the running count."""
        one = (int(u.get("promptTokenCount") or 0) + int(u.get("toolUsePromptTokenCount") or 0),
               int(u.get("candidatesTokenCount") or 0) + int(u.get("thoughtsTokenCount") or 0),
               int(u.get("cachedContentTokenCount") or 0))
        with _emit_lock:     # (relay threads can finish together: keep the totals in order)
            spent["total"] = tot = [a + b for a, b in zip(spent["total"], one)]
            emit({"type": "_devin_acp", "kind": "usage", "model": args.model or "", "input_tokens": tot[0],
                  "output_tokens": tot[1], "cached_tokens": tot[2]})
    if agy:
        import shutil
        import tempfile
        # A settings folder of its own (not this computer's ~/.gemini), outside the workspace.
        home = tempfile.mkdtemp(prefix="wetlab-antigravity-")
        os.makedirs(os.path.join(home, "antigravity-cli"))
        with open(os.path.join(home, "antigravity-cli", "settings.json"), "w") as f:
            json.dump(ANTIGRAVITY_SETTINGS, f)
        env = dict(os.environ)
        if not env.get("GEMINI_API_KEY"):
            emit({"type": "_raw", "text": "Error: Gemini needs a Gemini API key (GEMINI_API_KEY) for this run"})
            return 1
        # Our own relay holds the key, refuses web tools and counts tokens as they're used. On
        # the hosted site it forwards to the model proxy (which holds the real key).
        env["GOOGLE_GEMINI_BASE_URL"], relay = gemini_relay(env["GEMINI_API_KEY"],
                                                            env.get("GOOGLE_GEMINI_BASE_URL", ""), gemini_spent)
        env["GEMINI_API_KEY"] = "relay"
        deny.append(home)
        cmd = ["antigravity", "acp", "--gemini-dir", home, "--disable-telemetry"]
    else:
        cmd = ["devin", "acp"] + (["--model", args.model] if args.model else [])
    proc = subprocess.Popen(cmd, cwd=args.workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
    write_lock = threading.Lock()
    pending: dict[int, list] = {}
    next_id = [0]
    session = [None]
    last_heard = [time.time()]
    open_tools: set[str] = set()
    # Devin sends _cognition.ai/thinking_complete when a thinking block ends; nothing marks a
    # start, so a block is open from its first thought chunk until that message.
    thinking = [False]
    raw = open(args.raw_log, "a") if args.raw_log else None

    def log_raw(direction, line):
        if raw:
            with write_lock:
                raw.write(json.dumps({"t": round(time.time(), 3), "dir": direction,
                                      "msg": line.rstrip("\n")}) + "\n")
                raw.flush()

    def send(obj):
        line = json.dumps(obj)
        log_raw("out", line)
        with write_lock:
            proc.stdin.write(line + "\n")
            proc.stdin.flush()

    def request(method, params):
        next_id[0] += 1
        rid = next_id[0]
        pending[rid] = [threading.Event(), None]
        send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        pending[rid][0].wait()
        reply = pending.pop(rid)[1]
        if "error" in reply:
            raise RuntimeError(f"{method}: {reply['error'].get('message', reply['error'])}")
        return reply["result"]

    # Streamed chunks of the same kind are joined until something else happens.
    buf = {"kind": None, "text": ""}
    tool_out: dict[str, str] = {}

    def flush():
        if buf["kind"] and buf["text"].strip():
            emit({"type": "_devin_acp", "kind": buf["kind"], "text": buf["text"].strip()})
        buf["kind"], buf["text"] = None, ""

    def on_update(u):
        what = u.get("sessionUpdate")
        if what == "agent_thought_chunk" and not agy:
            thinking[0] = True
        if what in ("agent_thought_chunk", "agent_message_chunk"):
            kind = "thinks" if what == "agent_thought_chunk" else "says"
            if buf["kind"] != kind:
                flush()
                buf["kind"] = kind
            buf["text"] += (u.get("content") or {}).get("text", "")
        elif what == "tool_call":
            flush()
            meta = u.get("_meta") or {}
            if u.get("status") not in ("completed", "failed"):
                open_tools.add(u.get("toolCallId"))
            emit({"type": "_devin_acp", "kind": "tool", "id": u.get("toolCallId"),
                  "name": meta.get("cognition.ai/inferenceToolName") or u.get("name") or u.get("kind") or "",
                  "title": u.get("title", ""), "input": u.get("rawInput") or {}})
        elif what == "usage_update" and not agy:
            # Devin sends one after each model reply, with that reply's tokens in _meta (input
            # counts the cached part too); the running total shows on the run's tag as it goes.
            # Each comes twice, the copy marked with a subagent_context: count a repeat once.
            meta = u.get("_meta") or {}
            one = tuple(int(meta.get(f"cognition.ai/{k}") or 0) for k in ("inputTokens", "outputTokens",
                                                                            "cachedReadTokens"))
            if not any(one) or ("cognition.ai/subagent_context" in meta and one == spent["last"]):
                return
            spent["last"] = one
            spent["total"] = [a + b for a, b in zip(spent["total"], one)]
            emit({"type": "_devin_acp", "kind": "usage", "model": spent["model"], "input_tokens": spent["total"][0],
                  "output_tokens": spent["total"][1], "cached_tokens": spent["total"][2]})
        elif what == "tool_call_update":
            tid = u.get("toolCallId")
            if u.get("content"):
                tool_out[tid] = _content_text(u["content"])
            if u.get("status") in ("completed", "failed"):
                open_tools.discard(tid)
                flush()
                emit({"type": "_devin_acp", "kind": "tool_result", "id": tid, "status": u["status"],
                      "text": tool_out.pop(tid, "")})

    def reader():
        for line in proc.stdout:
            last_heard[0] = time.time()
            log_raw("in", line)
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "id" in m and ("result" in m or "error" in m) and m["id"] in pending:
                pending[m["id"]][1] = m
                pending[m["id"]][0].set()
            elif m.get("method") == "session/request_permission":
                opts = m["params"].get("options", [])
                call = m["params"].get("toolCall") or {}
                ok = allowed(call)
                want = "allow_once" if ok else "reject"
                pick = next((o for o in opts if o.get("kind", "").startswith(want)), None)
                if pick is None:
                    ok = False
                    pick = next((o for o in opts if o.get("kind", "").startswith("reject")), None)
                outcome = {"outcome": "selected", "optionId": pick["optionId"]} if pick \
                    else {"outcome": "cancelled"}
                send({"jsonrpc": "2.0", "id": m["id"], "result": {"outcome": outcome}})
                emit({"type": "_devin_acp", "kind": "says",
                      "text": f"[permission {'allowed' if ok else 'refused'}] {call.get('title', '')}"})
            elif m.get("method") == "session/update":
                on_update(m["params"].get("update") or {})
            elif m.get("method") == "_cognition.ai/thinking_complete":
                thinking[0] = False
            elif m.get("method") == "_cognition.ai/agent_stopped":
                # Devin's per-turn totals: the model it ran and the tokens it used.
                # Its stats count only the last reply's tokens: the running total above stays
                # (unless Devin sent no usage updates).
                st = m["params"].get("stats") or {}
                spent["model"] = st.get("modelLabel", "") or spent["model"]
                tot = spent["total"]
                emit({"type": "_devin_acp", "kind": "usage", "model": spent["model"],
                      "input_tokens": tot[0] or st.get("inputTokens") or 0,
                      "output_tokens": tot[1] or st.get("outputTokens") or 0, "cached_tokens": tot[2]})
            elif "id" in m and "method" in m:
                # A request we don't serve (we offered no fs or terminal): say so instead of
                # leaving Devin waiting for an answer that never comes.
                send({"jsonrpc": "2.0", "id": m["id"],
                      "error": {"code": -32601, "message": f"method not supported: {m['method']}"}})
                flush()
                emit({"type": "_devin_acp", "kind": "says",
                      "text": f"[unsupported ACP request refused] {m['method']}"})
        flush()
        for p in list(pending.values()):   # Devin exited: release anyone waiting
            p[1] = {"error": {"message": f"{args.cli} acp exited"}}
            p[0].set()

    threading.Thread(target=reader, daemon=True).start()

    def stop(*_):
        # Ctrl-C from the recorder (time limit): ask Devin to cancel the turn.
        if session[0]:
            send({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": session[0]}})
    signal.signal(signal.SIGINT, stop)

    stalled = threading.Event()

    def watchdog():
        # A tool can legitimately run for a while, and so can a thinking block Devin hasn't closed;
        # silence with nothing running means Devin is stuck.
        while proc.poll() is None:
            time.sleep(2)
            limit = args.thinking_timeout if thinking[0] else args.idle_timeout
            if open_tools:
                last_heard[0] = max(last_heard[0], time.time() - 2)
            elif session[0] and limit > 0 and time.time() - last_heard[0] > limit:
                stalled.set()
                flush()
                emit({"type": "_raw", "text": f"Error: {'Antigravity' if agy else 'Devin'} sent nothing over ACP for "
                                              f"{limit:.0f} s{' mid-thought' if thinking[0] else ''}; cancelling the run"})
                stop()
                time.sleep(15)
                proc.terminate()
                return
    if args.idle_timeout > 0:
        threading.Thread(target=watchdog, daemon=True).start()

    code = 0
    try:
        request("initialize", {"protocolVersion": 1, "clientCapabilities": {
            "fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False}})
        session[0] = request("session/new", {"cwd": workspace,
                                             "mcpServers": json.loads(args.mcp)})["sessionId"]
        if agy and args.model:
            request("session/set_model", {"sessionId": session[0], "modelId": args.model})
        text = open(args.prompt_file, encoding="utf-8").read() if args.prompt_file else args.prompt
        blocks = [{"type": "text", "text": text}]
        for f in args.image:
            with open(f, "rb") as fh:
                data = fh.read()
            mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
            blocks.append({"type": "image", "mimeType": mime, "data": base64.b64encode(data).decode()})
        res = request("session/prompt", {"sessionId": session[0], "prompt": blocks})
        flush()
        u = res.get("usage") or {}
        if agy and u:    # Antigravity's totals for the turn (the relay's count also has its side calls)
            tot = spent["total"]
            emit({"type": "_devin_acp", "kind": "usage", "model": args.model or "",
                  "input_tokens": max(tot[0], u.get("inputTokens") or 0),
                  "output_tokens": max(tot[1], (u.get("outputTokens") or 0) + (u.get("thoughtTokens") or 0)),
                  "cached_tokens": max(tot[2], u.get("cachedReadTokens") or 0)})
        emit({"type": "_devin_acp", "kind": "end", "stop_reason": res.get("stopReason")})
        if stalled.is_set():
            code = 1
    except RuntimeError as e:
        emit({"type": "_raw", "text": f"Error: {e}"})
        code = 1
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    if relay:
        relay.shutdown()
    if home:
        shutil.rmtree(home, ignore_errors=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
