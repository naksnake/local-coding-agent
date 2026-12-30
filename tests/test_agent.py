from conftest import call, reply

from localcode.llm import ChatResponse


def tool_msgs(agent):
    return [m["content"] for m in agent.messages if m["role"] == "tool"]


def test_simple_reply(make_agent):
    a = make_agent([ChatResponse(content="hi", finish_reason="stop")])
    r = a.run_turn("yo")
    assert r.status == "ok" and r.text == "hi"


def test_tool_roundtrip_and_parallel(make_agent, proj):
    (proj / "a.txt").write_text("A")
    (proj / "b.txt").write_text("B")
    a = make_agent([reply(call("read_file", {"path": "a.txt"}, "1"),
                          call("read_file", {"path": "b.txt"}, "2")), reply(content="fin")])
    assert a.run_turn("go").status == "ok"
    msgs = [m for m in a.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in msgs] == ["1", "2"]
    assert "A" in msgs[0]["content"] and "B" in msgs[1]["content"]


def test_unknown_tool_and_missing_args(make_agent):
    a = make_agent([reply(call("nope")), reply(call("read_file", {})), reply(content="ok")])
    assert a.run_turn("x").status == "ok"
    t = tool_msgs(a)
    assert "unknown tool" in t[0] and "missing required" in t[1]


def test_bad_json_retries_then_aborts(make_agent):
    a = make_agent([reply(call("read_file", f"{{bad{i}")) for i in range(5)])
    r = a.run_turn("x")
    assert r.status == "bad_calls" and len(tool_msgs(a)) == 3
    assert all("invalid JSON" in t for t in tool_msgs(a))
    # history stays valid for the server: arguments stored as parseable JSON
    assert a.messages[1]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_bad_json_recovers(make_agent, proj):
    (proj / "a.txt").write_text("A")
    a = make_agent([reply(call("read_file", "{bad")), reply(call("read_file", {"path": "a.txt"})),
                    reply(content="ok")])
    assert a.run_turn("x").status == "ok"


def test_loop_detection(make_agent, proj):
    (proj / "a.txt").write_text("A")
    same = lambda: reply(call("read_file", {"path": "a.txt"}))  # noqa: E731
    a = make_agent([same() for _ in range(10)])
    r = a.run_turn("x")
    assert r.status == "loop" and len(a.client.calls) == 3


def test_max_steps(make_agent, proj):
    (proj / "a.txt").write_text("A")
    script = [reply(call("read_file", {"path": "a.txt", "start_line": i})) for i in range(1, 9)]
    a = make_agent(script, max_steps=4)
    assert a.run_turn("x").status == "max_steps" and len(a.client.calls) == 4


def test_text_fallback_auto(make_agent, proj):
    (proj / "a.txt").write_text("A")
    txt = '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
    a = make_agent([ChatResponse(content=txt, finish_reason="stop"), reply(content="done")])
    assert a.run_turn("x").status == "ok"
    assert "A" in tool_msgs(a)[0]


def test_text_mode_has_no_tools_param(make_agent, proj):
    (proj / "a.txt").write_text("A")
    txt = '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
    a = make_agent([ChatResponse(content=txt), reply(content="done")], tool_call_mode="text")
    assert a.run_turn("x").status == "ok"
    assert a.client.calls[0][1] is None
    assert "<tool_response" in a.messages[2]["content"]


def test_write_denied_noninteractive_and_allowed(make_agent, proj):
    script = lambda: [reply(call("write_file", {"path": "n.txt", "content": "x"})),  # noqa: E731
                      reply(content="ok")]
    a = make_agent(script(), mode="ask")
    a.run_turn("x")
    assert not (proj / "n.txt").exists() and "denied" in tool_msgs(a)[0]
    b = make_agent(script(), mode="auto-edit")
    b.run_turn("x")
    assert (proj / "n.txt").read_text() == "x"


def test_length_warning(make_agent):
    warned = []
    a = make_agent([ChatResponse(content="cut", finish_reason="length")])
    a.ui.warn = warned.append
    r = a.run_turn("x")
    assert warned and r.status == "length"


def test_interrupt_rolls_back(make_agent, monkeypatch):
    a = make_agent([])
    monkeypatch.setattr(a.client, "chat", lambda *a_, **k: (_ for _ in ()).throw(KeyboardInterrupt))
    r = a.run_turn("hello")
    assert r.status == "interrupted"
    assert [m["role"] for m in a.messages] == ["user", "assistant"]


def test_llm_error_drops_user_msg(make_agent, monkeypatch):
    from localcode.llm import LLMError
    a = make_agent([])
    monkeypatch.setattr(a.client, "chat", lambda *a_, **k: (_ for _ in ()).throw(LLMError("down")))
    assert a.run_turn("x").status == "error" and a.messages == []
