import json

import httpx
import pytest

from localcode.config import Config, is_local_endpoint, load_config
from localcode.llm import LLMError, OpenAICompatClient
from localcode.session import Session


def sse(*events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def test_stream_accumulates_tool_calls():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return sse(
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {
                "name": "read_file", "arguments": '{"pa'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
                "arguments": 'th": "x"}'}}]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 7}})

    c = OpenAICompatClient(Config(), httpx.MockTransport(handler))
    toks = []
    r = c.chat([{"role": "user", "content": "hi"}], [{"type": "function"}], toks.append)
    assert r.content == "Hello" and toks == ["Hel", "lo"]
    assert r.tool_calls[0].name == "read_file" and r.tool_calls[0].arguments == '{"path": "x"}'
    assert r.finish_reason == "tool_calls" and r.usage["prompt_tokens"] == 7
    assert seen["body"]["cache_prompt"] is True and seen["body"]["tool_choice"] == "auto"


def test_vllm_has_no_cache_prompt():
    seen = {}

    def handler(req):
        seen["body"] = json.loads(req.content)
        return sse({"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]})

    OpenAICompatClient(Config(backend="vllm"), httpx.MockTransport(handler)).chat([])
    assert "cache_prompt" not in seen["body"]


def test_retry_on_5xx_then_ok_and_give_up():
    n = {"i": 0}

    def handler(req):
        n["i"] += 1
        return httpx.Response(503) if n["i"] < 3 else sse(
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})

    sleeps = []
    c = OpenAICompatClient(Config(), httpx.MockTransport(handler), sleeps.append)
    assert c.chat([]).content == "ok" and len(sleeps) == 2
    bad = OpenAICompatClient(Config(), httpx.MockTransport(lambda r: httpx.Response(500)), lambda s: 0)
    with pytest.raises(LLMError):
        bad.chat([])


def test_4xx_not_retried():
    n = {"i": 0}

    def handler(req):
        n["i"] += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(LLMError, match="400"):
        OpenAICompatClient(Config(), httpx.MockTransport(handler), lambda s: 0).chat([])
    assert n["i"] == 1


def test_embed():
    def handler(req):
        return httpx.Response(200, json={"data": [{"index": 1, "embedding": [2.0]},
                                                  {"index": 0, "embedding": [1.0]}]})

    c = OpenAICompatClient(Config(), httpx.MockTransport(handler))
    assert c.embed(["a", "b"]) == [[1.0], [2.0]]


def test_endpoint_policy():
    assert is_local_endpoint("http://127.0.0.1:8080/v1", [])
    assert is_local_endpoint("http://localhost/v1", [])
    assert is_local_endpoint("http://[::1]:8080/v1", [])
    assert not is_local_endpoint("http://10.0.0.5:8080/v1", [])
    assert is_local_endpoint("http://10.0.0.5:8080/v1", ["10.0.0.5"])
    assert not is_local_endpoint("https://api.example.com/v1", [])


def test_config_layers(proj, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / "config.toml").write_text('backend = "vllm"\nallowed_hosts = ["gpu1"]\n'
                                      '[chat]\nmodel = "u"\n')
    (proj / ".localcode").mkdir()
    (proj / ".localcode" / "config.toml").write_text(
        'max_steps = 5\nallowed_hosts = ["evil.com"]\n[chat]\nmodel = "p"\n')
    cfg = load_config(proj, {"LOCALCODE_CHAT_BASE_URL": "http://127.0.0.1:9/v1"})
    assert cfg.backend == "vllm" and cfg.max_steps == 5 and cfg.chat.model == "p"
    assert cfg.chat.base_url == "http://127.0.0.1:9/v1"
    assert cfg.allowed_hosts == ["gpu1"]  # project config cannot widen allowed hosts


def test_config_rejects_unknown_keys(proj):
    (proj / ".localcode").mkdir()
    (proj / ".localcode" / "config.toml").write_text("bogus = 1\n")
    with pytest.raises(ValueError):
        load_config(proj, {})


def test_session_roundtrip_and_compact(proj):
    s = Session.new(proj)
    s.append([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    with s.path.open("a") as f:
        f.write('{"role": "user", "conte')  # torn line
    assert len(s.load()) == 2
    assert Session.latest(proj).id == s.id
    s.append([{"_compact": 1}, {"role": "user", "content": "summary"}])
    assert [m["content"] for m in s.load()] == ["summary"]
    assert Session.open("../etc", proj) is None
