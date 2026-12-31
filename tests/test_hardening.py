import json
import sys
import time
import tomllib

import httpx
import pytest
from conftest import FakeClient, call, reply

from localcode import ops
from localcode.config import Config, load_config
from localcode.llm import ChatResponse, LLMError, OpenAICompatClient
from localcode.permissions import Permissions
from localcode.sandbox import MAX_CAPTURE, build_run_args, default_runner
from localcode.tools import Ctx, WriteFile


def sse(*events):
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return httpx.MockTransport(lambda r: httpx.Response(200, content=body.encode()))


def client(transport):
    return OpenAICompatClient(Config(), transport, lambda s: None)


def test_midstream_error_is_not_an_empty_reply():
    with pytest.raises(LLMError, match="context size"):
        client(sse({"error": {"message": "exceeds the available context size"}})).chat([])


def test_5xx_body_reported_and_dict_arguments_tolerated():
    fail = httpx.MockTransport(lambda r: httpx.Response(500, text="template render failed"))
    with pytest.raises(LLMError, match="template render failed"):
        client(fail).chat([])
    r = client(sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {
        "name": "glob", "arguments": {"pattern": "*"}}}]}}]})).chat([])
    assert json.loads(r.tool_calls[0].arguments) == {"pattern": "*"}


def test_runner_bounds_huge_output():
    code = "import sys\nfor i in range(3000): sys.stdout.write(str(i).rjust(1023) + '\\n')"
    rc, out = default_runner([sys.executable, "-c", code], 30)
    assert rc == 0 and len(out) < 2 * MAX_CAPTURE + 100 and "bytes dropped" in out
    assert out.rstrip().endswith("2999")


def test_runner_background_child_and_timeout():
    start = time.monotonic()
    rc, out = default_runner(["bash", "-c", "sleep 30 & echo started"], 20)
    assert rc == 0 and "started" in out and time.monotonic() - start < 5
    with pytest.raises(TimeoutError, match="early"):
        default_runner(["bash", "-c", "echo early; sleep 30"], 0.5)
    with pytest.raises(TimeoutError):  # closed stdout must not escape the deadline
        default_runner(["bash", "-c", "exec >&- 2>&-; sleep 30"], 0.5)
    assert time.monotonic() - start < 10
    assert default_runner(["no-such-binary-xyz"])[0] == 127


def test_sandbox_masks_secrets_and_never_runs_as_root(proj):
    for rel in (".env", "svc/.env.prod", "id_rsa", ".env.example", "a,b.pem", "main.py"):
        (proj / rel).parent.mkdir(exist_ok=True)
        (proj / rel).write_text("x")
    (proj / ".aws").mkdir()
    args = build_run_args("n", proj, Config().sandbox, 0, 0)
    assert args[args.index("--user") + 1] == "1000:1000"
    masks = [args[i + 1] for i, a in enumerate(args) if a == "--mount"]
    joined = " ".join(masks)
    assert "target=/workspace/.env," in joined and "target=/workspace/svc/.env.prod," in joined
    assert "target=/workspace/id_rsa," in joined and '"target=/workspace/a,b.pem"' in joined
    assert len(masks) == 4 and all("source=/dev/null" in m and "readonly" in m for m in masks)
    assert "/workspace/.aws:ro" in args


def test_auto_approved_write_still_shows_diff(proj):
    shown = []
    p = Permissions("auto-edit")
    p.show = shown.append
    assert p.authorize(WriteFile(), {"path": "a", "content": "new"}, Ctx(proj, Config()))[0]
    assert "+new" in shown[0]


def test_context_warning(make_agent):
    warned = []
    a = make_agent([ChatResponse(content="x", usage={"total_tokens": 900})], context_tokens=1000)
    a.ui.warn = warned.append
    a.run_turn("hi")
    assert "/compact" in warned[0]


def test_init_config_round_trip(proj, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALCODE_HOME", str(tmp_path / "h"))
    (tmp_path / "h").mkdir()
    text = ops.render_config({"backend": "vllm", "ctx": "32768", "sandbox": "docker",
                              "models_dir": 'C:\\odd "dir"'})
    tomllib.loads(text)
    (tmp_path / "h" / "config.toml").write_text(text)
    c = load_config(proj, {})
    assert c.context_tokens == 32768 and c.models.dir == 'C:\\odd "dir"'


def services(tmp_path, backend="llama.cpp", files=()):
    models = tmp_path / "m"
    models.mkdir(exist_ok=True)
    for f in files:
        (models / f).write_text("x")
    (tmp_path / ".env").write_text(f"MODELS_DIR={models}\n")
    return ops.up_services(Config(backend=backend, deploy_dir=str(tmp_path)), False)


def test_up_services(tmp_path):
    assert services(tmp_path)[0] == [] and "model pull" in services(tmp_path)[1]
    got, note = services(tmp_path, files=["chat.gguf"])
    assert got == ["llamacpp-chat"] and "embedding" in note
    assert services(tmp_path, files=["chat.gguf", "embed.gguf"])[0] == ["llamacpp-chat",
                                                                        "llamacpp-embed"]
    assert services(tmp_path, "vllm", ["embed.gguf"])[0] == ["vllm", "llamacpp-embed"]
    calls = []
    c = Config(backend="vllm", deploy_dir=str(tmp_path))
    ops.compose_up(c, True, lambda a, t=None, **k: calls.append(a) or (0, ""))
    assert calls[0][-3:] == ["vllm", "llamacpp-embed", "searxng"]
    assert calls[0].count("--profile") == 3


def test_tool_call_after_all_fixes(make_agent, proj):
    (proj / "a.txt").write_text("A")
    a = make_agent([reply(call("read_file", {"path": "a.txt"})), reply(content="ok")])
    assert a.run_turn("go").status == "ok" and isinstance(a.client, FakeClient)
