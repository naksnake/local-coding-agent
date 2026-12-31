import hashlib
import json
import sqlite3

import pytest
from conftest import FakeClient

from localcode.config import Config, home_dir
from localcode.llm import LLMError
from localcode.rag import BackgroundIndexer, Index, RagError, chunk, list_files, readable, terms
from localcode.tools import CodebaseSearch, Ctx, EditFile, ToolError


class Embedder(FakeClient):
    """Deterministic bag-of-words embeddings."""

    def __init__(self, salt="", fail_after=None):
        super().__init__([])
        self.salt, self.fail_after, self.inputs = salt, fail_after, []

    def embed(self, texts):
        out = []
        for t in texts:
            if "probe" not in t:
                if self.fail_after is not None and len(self.inputs) >= self.fail_after:
                    raise LLMError("server went away")
                self.inputs.append(t)
            v = [0.01] * 64
            for w in terms(t).split():
                v[int(hashlib.md5((self.salt + w).encode()).hexdigest(), 16) % 64] += 1.0
            out.append(v)
        return out


def write(proj, rel, text):
    p = proj / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def sample(proj):
    write(proj, "src/auth.py", "def verifyUserPassword(user, pw):\n    return check_hash(pw)\n")
    write(proj, "src/db.py", "def open_database_connection(url):\n    return connect(url)\n")
    write(proj, "docs/guide.md", "# Setup\n" + "install steps\n" * 8 + "# Deploy\n" + "ship it\n" * 8)


def index(proj, client=None, **kw):
    return Index(proj, Config(**kw.pop("cfg", {})), client or Embedder(), **kw)


@pytest.mark.parametrize("use_rg", [True, False])
def test_listing_honours_gitignore_and_policy(proj, tmp_path, monkeypatch, use_rg):
    import shutil
    import subprocess

    if not use_rg:
        real = shutil.which
        monkeypatch.setattr(shutil, "which", lambda n: None if n == "rg" else real(n))
        subprocess.run(["git", "init", "-q"], cwd=proj, check=True)
    sample(proj)
    write(proj, ".gitignore", "secret_dir/\n*.log\n")
    write(proj, "secret_dir/x.py", "x")
    write(proj, "a.log", "x")
    files = list_files(proj)
    assert "src/auth.py" in files and "a.log" not in files and "secret_dir/x.py" not in files
    (tmp_path / "outside.txt").write_text("outside")
    (proj / "link.py").symlink_to(tmp_path / "outside.txt")
    for rel, text in ((".env", "K=1"), ("id_rsa", "k"), ("server.pem", "k"), ("credentials", "k"),
                      ("package-lock.json", "{}"), ("node_modules/m/i.js", "x"), ("big.py", "x" * 1_000_001),
                      ("app.min.js", "x")):
        write(proj, rel, text)
        assert readable(proj, rel) is None, rel
    (proj / "bin.dat").write_bytes(b"\x00\x01")
    assert readable(proj, "bin.dat") is None and readable(proj, "link.py") is None
    assert readable(proj, "../outside.txt") is None and readable(proj, "src/auth.py")


def test_no_rg_no_git_refuses(proj, monkeypatch):
    import shutil

    monkeypatch.setattr(shutil, "which", lambda n: None)
    with pytest.raises(RagError, match="ripgrep"):
        list_files(proj)


def test_chunking_and_terms():
    spans = [(a, b) for a, b, _ in chunk("a.py", "\n".join(map(str, range(150))), 60, 10)]
    assert spans == [(1, 60), (51, 110), (101, 150)]
    doc = chunk("d.md", "# A\n" + "a\n" * 8 + "# B\n" + "b\n" * 8 + "```\n# not a heading\n```\n")
    assert [c[2].splitlines()[0] for c in doc] == ["# A", "# B"]
    long = chunk("m.js", "\n".join(["x" * 1500] * 10))
    assert all(len(body) <= 4000 for _, _, body in long) and long[-1][1] == 10
    assert {"get", "user", "name", "getusername"} <= set(terms("getUserName").split())
    assert {"open", "database"} <= set(terms("open_database").split())
    assert {"http", "server"} <= set(terms("HTTPServer").split())


@pytest.mark.parametrize("use_vec", [True, False])
def test_search(proj, use_vec):
    sample(proj)
    idx = index(proj, use_vec=use_vec)
    st = idx.update()
    assert st.indexed == 3 and st.embedded >= 4
    assert "src/auth.py" in idx.search("verify user password", 1)
    assert "src/db.py" in idx.search("database connection", 1)
    out = idx.search("password", 5, "docs/**/*.md")
    assert "docs/guide.md" in out and "auth.py" not in out
    assert (proj / ".localcode" / ".gitignore").read_text() == "index.db*\n"
    assert ("sqlite-vec" if use_vec else "numpy") in idx.status()


def test_incremental(proj):
    write(proj, "a.py", "".join(f"line_{i} = {i}\n" for i in range(150)))
    write(proj, "b.py", "keep = 1\n")
    client = Embedder()
    idx = index(proj, client)
    idx.update()
    n = len(client.inputs)
    st = idx.update()
    assert st.indexed == 0 and st.skipped == 2 and len(client.inputs) == n
    text = (proj / "a.py").read_text().replace("line_149 = 149", "line_149 = 'changed'")
    (proj / "a.py").write_text(text)
    st = idx.update()
    assert st.embedded == 1 and st.reused == 2  # only the last chunk changed
    (proj / "b.py").unlink()
    assert idx.update().removed == 1 and "b.py" not in idx.search("keep")
    write(proj, ".gitignore", "a.py\n")
    assert idx.update().removed == 1


def test_interrupted_then_resumed(proj):
    for i in range(4):
        write(proj, f"f{i}.py", f"value_{i} = {i}\n")
    idx = index(proj, Embedder(fail_after=2))
    with pytest.raises(RagError, match="續傳"):
        idx.update()
    ok = Embedder()
    idx.client = ok
    st = idx.update()
    assert st.indexed == 2 and st.skipped == 2 and len(ok.inputs) == 2


def test_model_change_requires_rebuild(proj):
    sample(proj)
    idx = index(proj)
    idx.update()
    idx.client = Embedder(salt="other-model")
    with pytest.raises(RagError, match="重建"):
        idx.update()
    out = idx.search("password")
    assert "重建" in out and "auth.py" in out  # keyword search still works
    idx.update(rebuild=True)
    assert "重建" not in idx.search("password")


def test_server_down_falls_back_to_keywords(proj):
    sample(proj)
    idx = index(proj)
    idx.update()
    idx.client = Embedder(fail_after=0)
    out = idx.search("verify password")
    assert "無法使用" in out and "auth.py" in out


def test_remote_embedding_endpoint_refused(proj):
    sample(proj)
    client = Embedder()
    idx = index(proj, client, cfg={"embedding": {"base_url": "https://api.example.com/v1"}})
    with pytest.raises(RagError, match="allowed_hosts"):
        idx.update()
    assert not client.inputs
    index(proj, client, cfg={"embedding": {"base_url": "http://gpu1:8081/v1"},
                             "allowed_hosts": ["gpu1"]}).update()


def test_model_prefixes_follow_active_model(proj):
    write(proj, "a.py", "x = 1\n")
    home_dir().mkdir(parents=True, exist_ok=True)
    (home_dir() / "state.json").write_text(json.dumps({"embedding": "nomic-embed-text-v1.5"}))
    client = Embedder()
    idx = index(proj, client)
    idx.update()
    assert client.inputs[0].startswith("search_document: a.py")


def test_tampered_index_cannot_read_outside(proj, tmp_path):
    write(proj, "a.py", "needle = 1\n")
    write(proj, ".env", "TOPSECRET=1\n")
    (tmp_path / "o.txt").write_text("needle OUTSIDE\n")
    idx = index(proj)
    idx.update()
    db = sqlite3.connect(idx.path)
    for i, path in enumerate(("../o.txt", ".env", str(tmp_path / "o.txt")), 100):
        db.execute("INSERT INTO chunks(id,path,start,stop,hash,vec) VALUES(?,?,1,5,'h',x'00')",
                   (i, path))
        db.execute("INSERT INTO fts(rowid, terms) VALUES(?, 'needle injected')", (i,))
    db.commit()
    db.close()
    out = idx.search("needle injected", 10)
    assert "OUTSIDE" not in out and "TOPSECRET" not in out


def test_symlinked_state_dir_refused(proj, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (proj / ".localcode").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(RagError, match="符號連結"):
        index(proj).update()
    assert not list((tmp_path / "elsewhere").iterdir())


def test_tool_message_when_not_built_and_background_update(proj):
    cfg = Config()
    idx = Index(proj, cfg, Embedder())
    ctx = Ctx(proj, cfg, index=idx, indexer=BackgroundIndexer(idx))
    ctx.on_write.append(ctx.indexer.notify_write)
    with pytest.raises(ToolError, match="尚未建立"):
        CodebaseSearch().run({"query": "x"}, ctx)
    write(proj, "a.py", "old_name = 1\n")
    idx.update()
    EditFile().run({"path": "a.py", "old_string": "old_name", "new_string": "freshIdentifier"}, ctx)
    ctx.indexer.wait()
    assert "freshIdentifier" in CodebaseSearch().run({"query": "fresh identifier"}, ctx)
    assert not ctx.indexer.busy()
