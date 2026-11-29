"""Gemini through Google's Antigravity CLI: its command, its models, and reading its trace."""
import json

from playground import accounts as ACCT
from playground import scenegen as SG
from wetlabsim import run_agent as RA
from wetlabsim import traces


def test_command_runs_antigravity_through_the_bridge(tmp_path):
    cmd = RA.build_command("antigravity", "Move the cube.", "gemini-4-carbon-high", tmp_path, tmp_path, "",
                           robot_url="http://robot", robot_token="tok")
    assert cmd[1].endswith("devin_acp.py") and cmd[cmd.index("--cli") + 1] == "antigravity"
    assert cmd[cmd.index("--model") + 1] == "gemini-4-carbon-high"
    assert cmd[cmd.index("--deny") + 1] == str(RA.ROOT)
    mcp = json.loads(cmd[cmd.index("--mcp") + 1])
    assert mcp[0]["name"] == "wetlab" and {"name": "WETLAB_ROBOT_TOKEN", "value": "tok"} in mcp[0]["env"]
    assert "Move the cube." in cmd[3]
    assert RA.workspace_leaks(tmp_path) == []      # it writes nothing into the workspace


def test_gemini_models_and_company():
    from playground.server import MODELS
    g = [m for m in MODELS if m["provider"] == "google"]
    assert [m["label"] for m in g] == ["Gemini 4 Neon", "Gemini 4 Carbon", "Gemini 4 Hydrogen"]
    assert all(m["agent"] == "antigravity" and m["model"].endswith("-high") for m in g)
    assert ACCT.AGENT_PROVIDER["antigravity"] == "google" and ACCT.PROVIDERS["google"]["label"] == "Gemini"
    assert [m["id"] for m in SG.SCENE_MODELS if m["provider"] == "google"] == \
        ["gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen"]


def test_trace_and_usage_from_antigravity():
    p = traces.Parser()
    steps = []
    for e in [{"type": "_devin_acp", "kind": "thinks", "text": "Look first"},
              {"type": "_devin_acp", "kind": "tool", "id": "a", "name": "run_command",
               "input": {"CommandLine": "python pick.py", "toolSummary": "x"}},
              {"type": "_devin_acp", "kind": "tool_result", "id": "a", "text": "picked"},
              {"type": "_devin_acp", "kind": "tool", "id": "b", "name": "write_file",
               "input": {"Path": "/w/pick.py", "Content": "print(1)"}},
              {"type": "_devin_acp", "kind": "tool", "id": "c", "name": "mcp_wetlab_look", "input": {"camera": "wrist"}},
              {"type": "_devin_acp", "kind": "tool", "id": "d", "name": "read_file", "input": {"Path": "/w/SITE.md"}}]:
        steps += p.feed(e)
    assert [(s.kind, s.text.split("\n")[0]) for s in steps] == [
        ("thinks", "Look first"), ("runs", "python pick.py"), ("output", "picked"), ("writes", "pick.py"),
        ("looks", "wrist camera"), ("reads", "SITE.md")]
    assert traces.model_label("gemini-4-carbon-high") == "Gemini 4 Carbon High"
    assert traces.model_label("gemini-3.8-flash") == "Gemini 3.8 Flash"
    m = traces.RunMeta("antigravity", "gemini-4-carbon-high")
    m.feed({"type": "_devin_acp", "kind": "usage", "model": "gemini-4-carbon-high",
            "input_tokens": 1000, "output_tokens": 70, "cached_tokens": 400})
    i = m.info()
    assert (i["agent_label"], i["provider"], i["tokens"], i["cached_tokens"]) == ("Antigravity", "Google", 1070, 400)
