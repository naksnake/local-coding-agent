"""Regression tests for bugs found in the final review."""

import gzip
import json
import time

import httpx
import pytest
from conftest import FakeClient, call, reply
from fakehf import FakeHF
from test_models import DATA, mgr

from localcode.agent import estimate_tokens
from localcode.config import Config, load_config
from localcode.download import Downloader, Policy
from localcode.llm import ChatResponse, LLMError
from localcode.models import ModelError
from localcode.paths import is_sensitive
from localcode.permissions import Permissions
from localcode.rag import BackgroundIndexer, Index
from localcode.sandbox import DockerSandbox
from localcode.session import Session
from localcode.tools import Bash, Ctx, EditFile, ToolError, WriteFile


def perm(proj, cmd1, cmd2):
    ans = iter(["always", "n"])
    p = Permissions("ask", lambda *_: next(ans))
    c = Ctx(proj, Config())
    p.authorize(Bash(), {"command": cmd1}, c)
    return p.authorize(Bash(), {"command": cmd2}, c)[0]


def test_always_ls_does_not_allow_chained_rm(proj):
    assert not perm(proj, "ls", "ls && rm -rf src")


def test_always_git_status_not_reset(proj):
    assert not perm(proj, "git status", "git reset --hard")


def test_write_git_hook_blocked(proj):
    (proj / ".git/hooks").mkdir(parents=True)
    with pytest.raises(ToolError):
        WriteFile().run({"path": ".git/hooks/pre-commit", "content": "x"}, Ctx(proj, Config()))


def test_case_insensitive_sensitive():
    assert is_sensitive(".ENV") and is_sensitive("ID_RSA")


def test_edit_keeps_non_utf8_bytes(proj):
    raw = "中文 a".encode("big5")
    (proj / "f").write_bytes(raw)
    try:
        EditFile().run({"path": "f", "old_string": "a", "new_string": "b"}, Ctx(proj, Config()))
    except ToolError:
        pass
    assert (proj / "f").read_bytes()[:4] == raw[:4]


def test_edit_crlf_multiline(proj):
    (proj / "f").write_bytes(b"a\r\nb\r\n")
    EditFile().run({"path": "f", "old_string": "a\nb", "new_string": "x\ny"}, Ctx(proj, Config()))


def test_project_cannot_enable_auto_edit(proj):
    (proj / ".localcode").mkdir()
    (proj / ".localcode/config.toml").write_text('mode="auto-edit"\n')
    assert load_config(proj, {}).mode == "ask"


def test_midturn_error_history(make_agent, proj):
    (proj / "a").write_text("A")
    a = make_agent([reply(call("read_file", {"path": "a"}))])
    orig = a.client.chat
    n = []

    def chat(*x, **k):
        n.append(1)
        if len(n) == 2:
            raise LLMError("down")
        return orig(*x, **k)

    a.client.chat = chat
    a.run_turn("q")
    assert [m["role"] for m in a.messages] == ["user", "assistant", "tool"]


def test_midturn_interrupt_no_duplicate(make_agent, proj):
    (proj / "a").write_text("A")
    a = make_agent([reply(call("read_file", {"path": "a"}))])
    orig = a.client.chat
    n = []

    def chat(*x, **k):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt
        return orig(*x, **k)

    a.client.chat = chat
    a.run_turn("q")
    assert [m["role"] for m in a.messages].count("user") == 1


def test_empty_session_does_not_shadow_resume(proj):
    s = Session.new(proj)
    s.append([{"role": "user", "content": "x"}])
    time.sleep(0.02)
    Session.new(proj)
    assert Session.latest(proj).load()


def test_empty_summary_keeps_history(make_agent):
    a = make_agent([reply(content="hi"), reply(content="")])
    a.run_turn("important")
    try:
        a.compact()
    except Exception:
        pass
    assert "important" in json.dumps(a.messages)


def test_repull_does_not_redownload(tmp_path):
    hf = FakeHF({"o/r": {"f.gguf": b"x" * 1000}})
    d = Downloader(Policy("https://huggingface.co"), hf.transport())
    u = "https://huggingface.co/o/r/resolve/main/f.gguf"
    d.download_file(u, tmp_path / "f.gguf")
    n = sum(r.url.host == "cdn-lfs.hf.co" and r.method == "GET" for r in hf.requests)
    d.download_file(u, tmp_path / "f.gguf")
    assert n == sum(r.url.host == "cdn-lfs.hf.co" and r.method == "GET" for r in hf.requests)


def test_gzip_small_file(tmp_path):
    def h(r):
        b = b'{"a":1}' * 50
        if "gzip" in r.headers.get("accept-encoding", ""):
            z = gzip.compress(b)
            return httpx.Response(200, content=z, headers={"content-encoding": "gzip", "content-length": str(len(z))})
        return httpx.Response(200, content=b)

    Downloader(Policy("https://huggingface.co"), httpx.MockTransport(h)).download_file(
        "https://huggingface.co/a", tmp_path / "c.json", need_hash=False
    )


def test_docker_hang_at_startup(proj):
    def r(*a, **k):
        raise TimeoutError("x")

    assert DockerSandbox(Config(), proj, r).available() is False


def test_ctrl_c_kills_container_process(proj):
    calls = []

    def r(argv, *a, **k):
        calls.append(argv[1])
        if argv[1] == "exec":
            raise KeyboardInterrupt
        return 0, "true"

    with pytest.raises(KeyboardInterrupt):
        DockerSandbox(Config(), proj, r).run("sleep 99", 9)
    assert "rm" in calls


def test_indexer_thread_survives_unexpected_error(proj):
    i = Index(proj, Config(), FakeClient([]))
    i.update = lambda *a, **k: 1 / 0
    b = BackgroundIndexer(i)
    b.submit()
    b.wait()
    time.sleep(0.05)
    assert b.thread.is_alive()


def test_long_history_is_trimmed(make_agent, proj):
    for i in range(8):
        (proj / f"f{i}").write_text(f"line of text {i}\n" * 600)
    a = make_agent([reply(call("read_file", {"path": f"f{i}"})) for i in range(8)], context_tokens=8000)
    a.run_turn("q")
    assert estimate_tokens(a.client.calls[-1][0]) < 8000


def test_use_interrupted_rolls_back(tmp_path):
    d = tmp_path / "deploy"
    d.mkdir()
    (d / ".env.models").write_text("CHAT_MODEL_FILE=old\n")
    n = []

    def r(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise KeyboardInterrupt
        return 0, ""

    m = mgr((d, tmp_path / "m"), FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}), runner=r)
    m.pull("m1")
    with pytest.raises(KeyboardInterrupt):
        m.use("m1")
    assert (d / ".env.models").read_text() == "CHAT_MODEL_FILE=old\n"


@pytest.mark.parametrize(
    "first,second,allowed",
    [
        ("pytest -q", "pytest tests", True),
        ("git status", "git status -s", True),
        ("uv run pytest", "uv run pytest -x", True),
        ("uv run pytest", "uv run ruff", False),
        ("uv run python a.py", "uv run python -c 1", False),
        ("git -c a=b log", "git -c x=y log", False),
        ("python a.py", "python b.py", False),
        ("python a.py", "python a.py", True),
        ("ls", "ls > x", False),
        ("ls", "ls $(rm x)", False),
        ("ls", "ls\nrm x", False),
    ],
)
def test_always_scope(proj, first, second, allowed):
    assert perm(proj, first, second) is allowed


@pytest.mark.parametrize(
    "names,expect",
    [
        (["M1-Q4.gguf", "m1-q4_0.gguf", "m1-q8.gguf"], ["M1-Q4.gguf"]),
        (
            ["m1-q4-00001-of-00002.gguf", "m1-q4-00002-of-00002.gguf", "x-q4-00001-of-00003.gguf"],
            ["m1-q4-00001-of-00002.gguf", "m1-q4-00002-of-00002.gguf"],
        ),
    ],
)
def test_pull_corrects_wrong_catalog_names(tmp_path, names, expect):
    (tmp_path / "deploy").mkdir()
    hf = FakeHF({"acme/m1-GGUF": {n: DATA + n.encode() for n in names}})
    rec = mgr((tmp_path / "deploy", tmp_path / "m"), hf).pull("m1")
    assert rec["files"] == expect and rec["main_file"] == expect[0]


def test_pull_reports_available_files_when_quant_missing(tmp_path):
    (tmp_path / "deploy").mkdir()
    hf = FakeHF({"acme/m1-GGUF": {"m1-q8.gguf": DATA}})
    with pytest.raises(ModelError, match="m1-q8.gguf"):
        mgr((tmp_path / "deploy", tmp_path / "m"), hf).pull("m1")


def test_import_id_cannot_escape(tmp_path):
    (tmp_path / "deploy").mkdir()
    (tmp_path / "x.gguf").write_bytes(DATA)
    with pytest.raises(ModelError, match="invalid model id"):
        mgr((tmp_path / "deploy", tmp_path / "m")).import_model(tmp_path / "x.gguf", "../../evil")


# ---- second review ----
def test_raw_json_tool_call(make_agent, proj):
    retracted = []
    (proj / "a.txt").write_text("AAA")
    for txt in ('{"name": "read_file", "arguments": {"path": "a.txt"}}',
                '```json\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n```'):
        a = make_agent([ChatResponse(content=txt), reply(content="done")])
        a.ui.retract = lambda: retracted.append(1)  # noqa: B023
        a.run_turn("x")
        assert any("AAA" in str(m.get("content")) for m in a.messages if m["role"] == "tool"), txt

    assert retracted == [1, 1]


def test_json_answer_is_not_a_tool_call(make_agent):
    txt = '{"name": "Alice", "arguments": {"x": 1}}'
    a = make_agent([ChatResponse(content=txt)])
    assert a.run_turn("give me json").text == txt
    doc = 'Example:\n```json\n{"name": "read_file", "arguments": {"path": "a"}}\n```\nThat is how it works.'
    a = make_agent([ChatResponse(content=doc)])
    assert a.run_turn("explain").text == doc



def test_trim_uses_server_token_counts(make_agent, proj):
    for i in range(6):
        (proj / f"f{i}").write_text(f"line of text {i}\n" * 300)
    script = [ChatResponse(tool_calls=reply(call("read_file", {"path": f"f{i}"})).tool_calls,
                           usage={"prompt_tokens": 0}) for i in range(6)]
    a = make_agent(script, context_tokens=8000)
    real = a.client.chat

    def chat(messages, tools=None, on_token=None):
        r = real(messages, tools, on_token)
        chars = len(json.dumps(messages)) + len(json.dumps(tools or []))
        r.usage = {"prompt_tokens": chars // 2}  # this model needs 2 chars per token
        return r

    a.client.chat = chat
    a.run_turn("q")
    sent = a.client.calls[-1]
    assert (len(json.dumps(sent[0])) + len(json.dumps(sent[1]))) // 2 < 8000

