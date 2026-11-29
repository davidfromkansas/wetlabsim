"""The model proxy: how an agent in a sandbox reaches Anthropic, OpenAI or Google without ever holding the key.

The agent's CLI is pointed here (Claude Code: ANTHROPIC_BASE_URL; Codex: OPENAI_BASE_URL, at
/openai/v1; Antigravity: GOOGLE_GEMINI_BASE_URL, at /gemini) with its run token where an API key
would go. Gemini calls that turn on Google Search or reading web pages are refused: a run gets
no web, as with Claude Code. A request with a live run token is
forwarded to the company with the real key: the lab owner's own key for that run (KEYS, set when
the run starts), else this process's ANTHROPIC_API_KEY. Anything else is refused. Responses,
streamed or not, are passed back as they arrive. Tokens and the dollars they cost are counted per
run token; a run on this process's own key is refused further calls once over its budget (a run
on the owner's own key has no dollar cap: they pay for it, and the time limit still stops it).
"""
from __future__ import annotations

import http.client
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from wetlabsim import robot_api as RA
from wetlabsim.devin_acp import GEMINI_HOST, web_tools_in
from wetlabsim.prices import ANTHROPIC_PRICES, anthropic_cost

UPSTREAM = "api.anthropic.com"
OPENAI_UPSTREAM = "api.openai.com"
OPENAI_PREFIX = "/openai"           # Codex's base URL is <proxy>/openai/v1
GEMINI_PREFIX = "/gemini"           # Antigravity's base URL is <proxy>/gemini
# The owner's own keys, per run token: {token: {"anthropic": key}, {"openai": key} or {"google": key}}.
KEYS: dict[str, dict[str, str]] = {}
BUDGET_USD = float(os.environ.get("WETLAB_RUN_BUDGET_USD", "3"))
PRICES = ANTHROPIC_PRICES      # dollars per million tokens, by model family (wetlabsim/prices.py)
_spent: dict[str, float] = {}
_lock = threading.Lock()


def spent(tok: str) -> float:
    with _lock:
        return _spent.get(tok, 0.0)


def _charge(tok: str, model: str, usage: dict):
    usd = anthropic_cost(model, usage)
    with _lock:
        _spent[tok] = _spent.get(tok, 0.0) + usd


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _deny(self, code, msg):
        body = json.dumps({"type": "error", "error": {"type": "permission_error", "message": msg}}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, method):
        tok = self.headers.get("x-api-key") or self.headers.get("x-goog-api-key") or RA.token_from(self.headers)
        if RA.TOKENS.lookup(tok) is None:
            return self._deny(401, "this endpoint takes a live run token")
        openai = self.path.startswith(OPENAI_PREFIX + "/")
        gemini = self.path.startswith(GEMINI_PREFIX + "/")
        own = KEYS.get(tok) or {}
        if gemini:
            key, company = own.get("google"), "Google"
        elif openai:
            key, company = own.get("openai"), "OpenAI"
        else:
            key, company = own.get("anthropic") or os.environ.get("ANTHROPIC_API_KEY", ""), "Anthropic"
        if not key:
            return self._deny(503, f"no {company} key for this run")
        if not own and spent(tok) >= BUDGET_USD:
            return self._deny(429, f"this run has used its ${BUDGET_USD:.2f} model budget")
        path = self.path[len(OPENAI_PREFIX):] if openai else self.path[len(GEMINI_PREFIX):] if gemini else self.path
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        if gemini and web_tools_in(body):
            return self._deny(403, "web search and web pages aren't available in this run")
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in ("host", "x-api-key", "x-goog-api-key", "authorization", "content-length",
                                        "connection", "accept-encoding")}
        if openai:
            headers["Authorization"] = f"Bearer {key}"
        elif gemini:
            headers["x-goog-api-key"] = key
        else:
            headers["x-api-key"] = key
        conn = http.client.HTTPSConnection(OPENAI_UPSTREAM if openai else GEMINI_HOST if gemini else UPSTREAM,
                                           timeout=600)
        conn.request(method, path, body=body, headers=headers)
        r = conn.getresponse()
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "content-encoding"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        model, usage, buf = "", {}, b""
        try:
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
                buf = (buf + chunk)[-200000:]
            self.wfile.write(b"0\r\n\r\n")
        finally:
            conn.close()
        # Count what this call cost: the usage blocks of a JSON reply or of a stream's events.
        text = buf.decode(errors="ignore")
        for part in [text] + [l[5:].strip() for l in text.splitlines() if l.startswith("data:")]:
            try:
                o = json.loads(part)
            except ValueError:
                continue
            msg = o.get("message", o) if isinstance(o, dict) else {}
            model = msg.get("model", model) if isinstance(msg, dict) else model
            u = (msg.get("usage") if isinstance(msg, dict) else None) or (o.get("usage") if isinstance(o, dict) else None)
            if u:
                for k, v in u.items():
                    if isinstance(v, int):
                        usage[k] = max(usage.get(k, 0), v)
        if usage and not openai and not gemini:
            _charge(tok, model, usage)

    def do_POST(self):
        self._forward("POST")

    def do_GET(self):
        self._forward("GET")


def serve(host: str, port: int) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), ProxyHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True, name="model-proxy").start()
    return srv
