"""Run `codex exec --json` and add its running token count to its output, as it goes.

    python codex_usage.py codex exec --json ... <prompt>

`codex exec --json` only reports tokens once, in turn.completed when the run ends, so a run's tag
showed "0 tok" the whole time. Codex does write a token_count event after every model reply to
its own session log ($CODEX_HOME/sessions/.../rollout-<time>-<thread id>.jsonl). This passes
Codex's output through unchanged and, alongside it, prints one line for each new running total
in that log:

    {"type": "_codex_usage", "input_tokens": ..., "cached_tokens": ..., "output_tokens": ...}

Standard library only: it runs in the agent's sandbox too. Ctrl-C and SIGTERM go on to Codex.
"""
from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import threading

_out = threading.Lock()


def _print(line: str):
    with _out:
        sys.stdout.write(line if line.endswith("\n") else line + "\n")
        sys.stdout.flush()


def usage_line(rollout_line: str) -> dict | None:
    """The running total in one line of Codex's session log, if it is a token_count event."""
    try:
        o = json.loads(rollout_line)
    except ValueError:
        return None
    p = o.get("payload") if isinstance(o, dict) else None
    if not (isinstance(p, dict) and p.get("type") == "token_count"):
        return None
    t = (p.get("info") or {}).get("total_token_usage") or {}
    if not t:
        return None
    return {"type": "_codex_usage", "input_tokens": int(t.get("input_tokens") or 0),
            "cached_tokens": int(t.get("cached_input_tokens") or 0),
            "output_tokens": int(t.get("output_tokens") or 0)}


def follow(home: pathlib.Path, thread: dict, done: threading.Event):
    """Prints each new running total from the session log of the thread Codex names."""
    path, pos, last = None, 0, None
    while True:
        finished = done.wait(1.0)
        if path is None and thread.get("id"):
            found = sorted((home / "sessions").rglob(f"rollout-*{thread['id']}.jsonl")) \
                if (home / "sessions").is_dir() else []
            path = found[-1] if found else None
        if path is not None:
            try:
                with open(path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
            except OSError:
                chunk = b""
            end = chunk.rfind(b"\n") + 1
            pos += end
            for ln in chunk[:end].decode("utf-8", "replace").splitlines():
                u = usage_line(ln)
                if u and u != last:
                    last = u
                    _print(json.dumps(u))
        if finished:
            return


def main(argv=None) -> int:
    cmd = list(sys.argv[1:] if argv is None else argv)
    if not cmd:
        raise SystemExit(__doc__)
    home = pathlib.Path(os.environ.get("CODEX_HOME") or pathlib.Path.home() / ".codex")
    # Codex's stderr stays its own (this process's), as when Codex runs by itself.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)

    def forward(sig, _frame):
        try:
            proc.send_signal(sig)
        except OSError:
            pass
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, forward)

    thread: dict = {}
    done = threading.Event()
    watcher = threading.Thread(target=follow, args=(home, thread, done), daemon=True)
    watcher.start()
    for line in proc.stdout:
        if not thread.get("id") and '"thread.started"' in line:
            try:
                thread["id"] = json.loads(line).get("thread_id")
            except ValueError:
                pass
        _print(line)
    code = proc.wait()
    done.set()
    watcher.join(timeout=5)
    return code


if __name__ == "__main__":
    sys.exit(main())
