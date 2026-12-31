import pytest

from localcode.config import Config
from localcode.tools import Ctx, EditFile, Glob, Grep, ReadFile, ToolError, WriteFile


@pytest.fixture
def ctx(proj):
    return Ctx(proj, Config())


def test_edit_unique(proj, ctx):
    (proj / "f.txt").write_text("a\nb\nc\n")
    EditFile().run({"path": "f.txt", "old_string": "b", "new_string": "B"}, ctx)
    assert (proj / "f.txt").read_text() == "a\nB\nc\n"


def test_edit_not_found_and_multiple(proj, ctx):
    (proj / "f.txt").write_text("x x\n")
    e = EditFile()
    with pytest.raises(ToolError, match="not found"):
        e.run({"path": "f.txt", "old_string": "zz", "new_string": "y"}, ctx)
    with pytest.raises(ToolError, match="2 times"):
        e.run({"path": "f.txt", "old_string": "x", "new_string": "y"}, ctx)
    e.run({"path": "f.txt", "old_string": "x", "new_string": "y", "replace_all": True}, ctx)
    assert (proj / "f.txt").read_text() == "y y\n"


def test_edit_identical_and_empty(proj, ctx):
    (proj / "f.txt").write_text("x")
    for old, new in (("x", "x"), ("", "y")):
        with pytest.raises(ToolError):
            EditFile().run({"path": "f.txt", "old_string": old, "new_string": new}, ctx)


def test_edit_preserves_crlf(proj, ctx):
    (proj / "f.txt").write_bytes(b"a\r\nb\r\n")
    EditFile().run({"path": "f.txt", "old_string": "a", "new_string": "A"}, ctx)
    assert (proj / "f.txt").read_bytes() == b"A\r\nb\r\n"


def test_write_preview_and_run(proj, ctx):
    w = WriteFile()
    assert "new file" in w.preview({"path": "d/n.txt", "content": "hi"}, ctx)
    w.run({"path": "d/n.txt", "content": "hi"}, ctx)
    assert (proj / "d" / "n.txt").read_text() == "hi"
    with pytest.raises(ToolError):
        w.run({"path": "../evil", "content": "x"}, ctx)
    with pytest.raises(ToolError):
        w.run({"path": ".env", "content": "x"}, ctx)


def test_read_ranges_and_binary(proj, ctx):
    (proj / "f.txt").write_text("\n".join(f"l{i}" for i in range(1, 11)))
    out = ReadFile().run({"path": "f.txt", "start_line": 3, "end_line": 4}, ctx)
    assert out.startswith("3\tl3\n4\tl4") and "of 10 lines" in out
    (proj / "b.bin").write_bytes(b"\x00\x01")
    with pytest.raises(ToolError, match="binary"):
        ReadFile().run({"path": "b.bin"}, ctx)


def test_grep_and_glob_skip_sensitive(proj, ctx):
    (proj / "a.py").write_text("secret_token = 1\n")
    (proj / ".env").write_text("secret_token=2\n")
    (proj / "node_modules").mkdir()
    (proj / "node_modules" / "x.js").write_text("secret_token")
    out = Grep().run({"pattern": "secret_token"}, ctx)
    assert "a.py" in out and ".env" not in out
    assert "a.py" in Glob().run({"pattern": "**/*"}, ctx)
    assert ".env" not in Glob().run({"pattern": "*"}, ctx)
    with pytest.raises(ToolError):
        Glob().run({"pattern": "../*"}, ctx)


def test_grep_python_fallback(proj, ctx, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: None)
    (proj / "a.py").write_text("hello\nWORLD\n")
    assert "a.py:2:WORLD" in Grep().run({"pattern": "world", "ignore_case": True}, ctx)


@pytest.mark.parametrize("use_rg", [True, False])
def test_grep_never_returns_sensitive_files(proj, ctx, monkeypatch, use_rg):
    if not use_rg:
        monkeypatch.setattr("shutil.which", lambda _: None)
    for name in (".env", "id_rsa", "server.key", "credentials", "ok.py"):
        (proj / name).write_text("API_KEY=x\n")
    for args in ({}, {"glob": ".env*"}, {"glob": "id_rsa"}, {"glob": "*.key"}, {"glob": "*"}):
        out = Grep().run({"pattern": "API_KEY", **args}, ctx)
        for name in (".env", "id_rsa", "server.key", "credentials"):
            assert name not in out, (args, out)
    assert "ok.py:1:API_KEY=x" in Grep().run({"pattern": "API_KEY"}, ctx)
