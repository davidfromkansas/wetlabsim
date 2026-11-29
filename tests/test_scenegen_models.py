"""Describe a scene / a photo with each kind of connection: Anthropic, OpenAI and Gemini API keys
(streamed). Devin doesn't build scenes. No real model is called: the API calls are stood in for."""
import json

import pytest

from playground import photoscene as PS
from playground import scenegen as SG


def _creds(monkeypatch, kind="key", secret="k_test"):
    monkeypatch.setattr(SG, "_cred", lambda provider, public: (kind, secret))


@pytest.mark.parametrize("model,stream", [("claude-opus-5-5", "_anthropic_stream"), ("gpt-6.2-astra", "_openai_stream"),
                                          ("gemini-4-carbon", "_gemini_stream")])
def test_ask_json_streams_api_keys(monkeypatch, model, stream):
    """API keys go through the streamed calls, so a long layout isn't cut off by a read timeout."""
    _creds(monkeypatch)
    seen = {}

    def fake(m, system, content, key, effort, on_think, on_text, stopped):
        seen.update(m=m, key=key, effort=effort, text=content[0]["text"])
        return 'Here it is: {"plan": 2}'
    monkeypatch.setattr(PS, stream, fake)
    assert SG.ask_json(model, "sys", "user words", public=True, effort="high") == {"plan": 2}
    assert seen == {"m": model, "key": "k_test", "effort": "high", "text": "user words"}


def test_only_anthropic_openai_and_gemini_build_scenes(monkeypatch):
    monkeypatch.setattr(SG.ACCT, "connected", lambda: {"anthropic", "openai", "google", "cognition", "typesafe"})
    ms = SG.models(public=True)
    assert {m["provider"] for m in ms} == {"anthropic", "openai", "google"}
    assert [m["id"] for m in ms if m["default"]] == ["claude-fable-5-2", "gpt-6.2-astra", "gemini-4-neon"]
    assert not any(m["id"].startswith("swe-") for m in ms)
    assert json.dumps(ms)          # plain data for the page


def test_gemini_stream_reads_thoughts_and_text(monkeypatch):
    """Gemini's streamed answer: thought parts go to the thinking view, the rest is the answer."""
    import io
    sent = {}
    events = [
        {"candidates": [{"content": {"parts": [{"text": "Planning the bench.", "thought": True}]}}]},
        {"candidates": [{"content": {"parts": [{"text": '{"plan"'}]}}]},
        {"candidates": [{"content": {"parts": [{"text": ': 3}'}]}, "finishReason": "STOP"}]},
    ]
    body = b"".join(b"data: " + json.dumps(e).encode() + b"\r\n\r\n" for e in events)

    def fake(url, headers, b, timeout=300.0):
        sent.update(url=url, headers=headers, body=b)
        return io.BytesIO(body)
    monkeypatch.setattr(PS, "_stream_lines", fake)
    thoughts, texts = [], []
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "AAAA"}}
    out = PS._gemini_stream("gemini-4-carbon", "sys", [img, {"type": "text", "text": "hi"}], "g_key", "high",
                            thoughts.append, texts.append, lambda: False)
    assert out == '{"plan": 3}' and texts[-1] == out
    assert "".join(thoughts).strip() == "Planning the bench."
    assert sent["url"].endswith("/models/gemini-4-carbon:streamGenerateContent?alt=sse")
    assert sent["headers"] == {"x-goog-api-key": "g_key"}
    assert sent["body"]["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert sent["body"]["contents"][0]["parts"] == [{"inlineData": {"mimeType": "image/jpeg", "data": "AAAA"}},
                                                    {"text": "hi"}]
    assert sent["body"]["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"


def test_gemini_refusal_is_an_error(monkeypatch):
    import io
    ev = {"candidates": [{"content": {"parts": []}, "finishReason": "SAFETY"}]}
    monkeypatch.setattr(PS, "_stream_lines", lambda *a, **k: io.BytesIO(b"data: " + json.dumps(ev).encode() + b"\n\n"))
    with pytest.raises(SG.ModelError, match="declined"):
        PS._gemini_stream("gemini-4-neon", "sys", [{"type": "text", "text": "x"}], "k", "low",
                          lambda t: None, lambda t: None, lambda: False)


def test_a_devin_model_is_refused(monkeypatch):
    _creds(monkeypatch)
    with pytest.raises(SG.ModelError, match="can't build scenes"):
        SG.ask_json("swe-2-max", "sys", "user", public=True)


def test_a_scene_being_built_keeps_the_container_open():
    """The container closes after minutes with no clicks; a running scene build counts as use."""
    import types
    from playground import server as srv
    from playground import photoscene as PS
    b = SG.Build.__new__(SG.Build)
    b.phase = "make"
    sess = types.SimpleNamespace(scenegen=b, runners={})
    saved = dict(srv.SESSIONS)
    try:
        srv.SESSIONS.clear()
        srv.SESSIONS["x"] = sess
        assert srv._building()
        b.phase = "done"
        assert not srv._building()
        p = PS.PhotoBuild.__new__(PS.PhotoBuild)
        p.phase = p.STEPS[0]
        sess.scenegen = p
        assert srv._building()
        sess.scenegen = None
        assert not srv._building()
    finally:
        srv.SESSIONS.clear()
        srv.SESSIONS.update(saved)
