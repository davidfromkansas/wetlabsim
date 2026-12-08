"""The run tag's token count rises while the run goes, for Codex, Devin and Gemini (not only at
the end). No robot needed: stand-in CLIs that speak each one's format."""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

FAKE_CODEX = r'''#!/usr/bin/env python3
import json, os, pathlib, sys, time
def out(o): sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
tid = "01a2-thread"
log = pathlib.Path(os.environ["CODEX_HOME"], "sessions", "2026", "12", "08", f"rollout-2026-12-08T18-00-00-{tid}.jsonl")
log.parent.mkdir(parents=True)
out({"type": "thread.started", "thread_id": tid}); out({"type": "turn.started"})
for n in (1, 2):
    with open(log, "a") as f:
        f.write(json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
            "input_tokens": 1000 * n, "cached_input_tokens": 500 * n, "output_tokens": 50 * n}}}}) + "\n")
    time.sleep(1.6)
    out({"type": "item.completed", "item": {"id": f"i{n}", "type": "agent_message", "text": f"step {n}"}})
out({"type": "turn.completed", "usage": {"input_tokens": 2000, "cached_input_tokens": 1000, "output_tokens": 100}})
'''

FAKE_DEVIN = r'''#!/usr/bin/env python3
import json, sys
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
def upd(u): send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s1", "update": u}})
for line in sys.stdin:
    m = json.loads(line)
    if m.get("method") == "initialize":
        send({"jsonrpc": "2.0", "id": m["id"], "result": {}})
    elif m.get("method") == "session/new":
        send({"jsonrpc": "2.0", "id": m["id"], "result": {"sessionId": "s1"}})
    elif m.get("method") == "session/prompt":
        for inp, outp, cached in ((11155, 88, 3840), (13661, 80, 0)):
            meta = {"cognition.ai/inputTokens": inp, "cognition.ai/outputTokens": outp}
            if cached:
                meta["cognition.ai/cachedReadTokens"] = cached
            # Devin sends each twice; the copy carries a subagent_context.
            upd({"sessionUpdate": "usage_update", "used": inp + outp, "size": 262144, "_meta": meta})
            upd({"sessionUpdate": "usage_update", "used": inp + outp, "size": 262144,
                 "_meta": {**meta, "cognition.ai/subagent_context": {"parentAgentId": "root"}}})
        upd({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "DONE"}})
        # Its stats hold only the last reply's tokens.
        send({"jsonrpc": "2.0", "method": "_cognition.ai/agent_stopped",
              "params": {"stats": {"modelLabel": "SWE-2 Flash High", "inputTokens": 13661, "outputTokens": 80}}})
        send({"jsonrpc": "2.0", "id": m["id"], "result": {"stopReason": "end_turn"}})
    elif m.get("method") == "session/cancel":
        break
'''


def _bin(tmp_path, name, src):
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    f = d / name
    f.write_text(src)
    f.chmod(0o755)
    return d


def test_codex_usage_adds_running_totals_while_codex_works(tmp_path):
    d = _bin(tmp_path, "codex", FAKE_CODEX)
    home = tmp_path / "codex-home"
    env = dict(os.environ, PATH=f"{d}{os.pathsep}{os.environ['PATH']}", CODEX_HOME=str(home))
    p = subprocess.run([sys.executable, str(ROOT / "wetlabsim" / "codex_usage.py"), "codex", "exec", "--json", "hi"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    lines = [json.loads(ln) for ln in p.stdout.splitlines()]
    types = [o["type"] for o in lines]
    usage = [o for o in lines if o["type"] == "_codex_usage"]
    assert usage[0] == {"type": "_codex_usage", "input_tokens": 1000, "cached_tokens": 500, "output_tokens": 50}
    assert usage[-1]["input_tokens"] == 2000 and usage[-1]["output_tokens"] == 100
    # The first count came before Codex finished, and Codex's own lines all came through unchanged.
    assert types.index("_codex_usage") < types.index("turn.completed")
    assert [t for t in types if t != "_codex_usage"] == ["thread.started", "turn.started", "item.completed",
                                                          "item.completed", "turn.completed"]


def test_run_meta_counts_codex_live_without_counting_twice():
    from wetlabsim import timeline, traces
    m = traces.RunMeta("codex", "gpt-6.2-astra")
    m.feed({"type": "_codex_usage", "input_tokens": 1000, "cached_tokens": 500, "output_tokens": 50})
    assert m.info()["tokens"] == 1050
    m.feed({"type": "_codex_usage", "input_tokens": 3000, "cached_tokens": 1000, "output_tokens": 100})
    m.feed({"type": "turn.completed", "usage": {"input_tokens": 3000, "cached_input_tokens": 1000, "output_tokens": 100}})
    assert (m.info()["tokens"], m.info()["cached_tokens"]) == (3100, 1000)
    calls = timeline._spend([
        {"type": "_codex_usage", "input_tokens": 1000, "output_tokens": 50, "_sim_time": 1},
        {"type": "_codex_usage", "input_tokens": 3000, "output_tokens": 100, "_sim_time": 5},
        {"type": "turn.completed", "usage": {"input_tokens": 3000, "output_tokens": 100}, "_sim_time": 6}],
        "codex", "gpt-6.2-astra", None)
    assert [c["tokens"] for c in calls] == [1050, 2050]


def test_devin_bridge_reports_running_total_once_per_reply(tmp_path):
    d = _bin(tmp_path, "devin", FAKE_DEVIN)
    ws = tmp_path / "ws"
    ws.mkdir()
    env = dict(os.environ, PATH=f"{d}{os.pathsep}{os.environ['PATH']}")
    p = subprocess.run([sys.executable, str(ROOT / "wetlabsim" / "devin_acp.py"), str(ws), "hi", "--mcp", "[]"],
                       env=env, capture_output=True, text=True, timeout=60)
    usage = [o for o in map(json.loads, p.stdout.splitlines()) if o.get("kind") == "usage"]
    assert [(u["input_tokens"], u["output_tokens"], u["cached_tokens"]) for u in usage] == [
        (11155, 88, 3840), (24816, 168, 3840), (24816, 168, 3840)]
    assert usage[-1]["model"] == "SWE-2 Flash High"


def test_gemini_usage_reads_a_stream_and_a_plain_answer():
    from wetlabsim.devin_acp import gemini_usage
    sse = (b'data: {"candidates": [], "usageMetadata": {"promptTokenCount": 10}}\r\n\r\n'
           b'data: {"candidates": [], "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4}}\r\n\r\n')
    assert gemini_usage(sse) == {"promptTokenCount": 10, "candidatesTokenCount": 4}
    assert gemini_usage(b'{"usageMetadata": {"promptTokenCount": 7}}') == {"promptTokenCount": 7}
    assert gemini_usage(b"not json") is None
