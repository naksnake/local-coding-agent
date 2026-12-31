import json
import os
import shutil
import subprocess

import pytest
from conftest import call, reply
from test_webui import web  # noqa: F401  (fixture)

from localcode import ops
from localcode.config import Config, load_config
from localcode.gitrepo import Git, GitError, git_tools, redact
from localcode.permissions import Permissions
from localcode.tools import Ctx, default_tools


def sh(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture(autouse=True)
def _clean_git(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    (tmp_path / "gitconfig").write_text("[user]\nname=T\nemail=t@example.com\n[init]\ndefaultBranch=main\n")


@pytest.fixture
def repo(proj):
    sh(proj, "init", "-q")
    (proj / "a.py").write_text("x = 1\n")
    (proj / "b.py").write_text("y = 1\n")
    sh(proj, "add", ".")
    sh(proj, "commit", "-qm", "first")
    return proj


def git(root, **kw):
    return Git(root, Config(git=kw))


def test_status_diff_commit(repo):
    (repo / "a.py").write_text("x = 2\n")
    (repo / "新 檔.txt").write_text("hi\n")
    (repo / "b.py").unlink()
    g = git(repo)
    st = {f["path"]: (f["status"], f["added"], f["removed"]) for f in g.status()["files"]}
    assert st == {"a.py": ("modified", 1, 1), "b.py": ("deleted", 0, 1), "新 檔.txt": ("new", 1, 0)}
    assert "+x = 2" in g.diff() and "+hi" in g.diff() and "+hi" not in g.diff(["a.py"])
    assert "修正" in g.commit(["a.py", "新 檔.txt", "b.py"], "修正\n\n內文")
    assert g.status()["files"] == [] and g.log()[0]["subject"] == "修正"
    assert "+x = 2" in g.show("HEAD") and "內文" in g.show("HEAD")
    for bad in ("--output=x", "HEAD:a.py", "main", "HEAD~1..HEAD"):
        with pytest.raises(GitError):
            g.show(bad)


def test_commit_only_selected_and_keeps_users_staging(repo):
    (repo / "a.py").write_text("x = 2\n")
    (repo / "b.py").write_text("y = 2\n")
    sh(repo, "add", "b.py")
    git(repo).commit(["a.py"], "only a")
    assert sh(repo, "show", "--name-only", "--format=", "HEAD").split() == ["a.py"]
    assert sh(repo, "diff", "--cached", "--name-only").split() == ["b.py"]


def test_first_commit_subdirectory_and_init(proj):
    g = git(proj)
    with pytest.raises(GitError, match="/git init"):
        g.status()
    (proj / "sub").mkdir()
    (proj / "sub" / "f.txt").write_text("1\n")
    (proj / "top.txt").write_text("1\n")
    g.init()
    assert ".env" in (proj / ".gitignore").read_text() and g.log() == []
    sub = git(proj / "sub")  # project root below the repository root
    assert [f["path"] for f in sub.status()["files"]] == ["f.txt"]
    sub.commit(["f.txt"], "sub")
    assert "+1" in sub.show("HEAD")
    with pytest.raises(GitError, match="沒有可提交"):
        sub.commit(["../top.txt"], "x")


def test_sensitive_files_never_shown_or_committed(repo):
    (repo / ".env").write_text("TOPSECRET=1\n")
    g = git(repo)
    assert g.status()["files"][0]["sensitive"] and "TOPSECRET" not in g.diff()
    with pytest.raises(GitError, match="敏感檔"):
        g.commit([".env"], "x")
    sh(repo, "add", "-f", ".env")
    sh(repo, "commit", "-qm", "oops")  # committed by hand: still not shown to the model
    assert "TOPSECRET" not in g.show("HEAD")
    (repo / ".env").write_text("TOPSECRET=2\n")
    assert "TOPSECRET" not in g.diff()


def test_secret_warning_in_approval_text(repo):
    (repo / "a.py").write_text("key = 'ghp_abcdefghijklmnopqrstuvwxyz123456'\n")
    text = git(repo).describe_commit(["a.py"], "add key")
    assert "⚠ a.py 可能含有密鑰(GitHub token)" in text and "add key" in text and "+key" in text


def test_hooks_do_not_run_unless_enabled(repo, tmp_path):
    flag = tmp_path / "ran"
    (repo / ".husky").mkdir()
    hook = repo / ".husky" / "pre-commit"
    hook.write_text(f"#!/bin/sh\ntouch {flag}\n")
    hook.chmod(0o755)
    sh(repo, "config", "core.hooksPath", ".husky")
    git(repo).commit([".husky/pre-commit"], "hook")
    assert not flag.exists()
    (repo / "a.py").write_text("x = 3\n")
    git(repo, run_hooks=True).commit(["a.py"], "with hook")
    assert flag.exists()


@pytest.mark.parametrize("key,value", [
    ("core.fsmonitor", "touch PWNED"), ("diff.x.textconv", "touch PWNED"), ("core.sshCommand", "sh"),
    ("filter.x.clean", "touch PWNED"), ("credential.helper", "!sh"), ("gpg.program", "sh"),
    ("credential.https://x.y.helper", "!sh"), ("protocol.ext.allow", "always")])
def test_repo_config_that_runs_programs_is_refused(repo, key, value):
    sh(repo, "config", key, value)
    (repo / ".gitattributes").write_text("* filter=x diff=x\n")
    (repo / "a.py").write_text("x = 9\n")
    with pytest.raises(GitError, match="trusted_repos"):
        git(repo).diff()
    assert not (repo / "PWNED").exists()


def test_repo_config_harmless_or_trusted(repo):
    sh(repo, "config", "core.fsmonitor", "true")
    sh(repo, "config", "filter.lfs.clean", "git-lfs clean -- %f")
    git(repo).status()
    sh(repo, "config", "credential.helper", "store")
    git(repo, trusted_repos=[str(repo)]).status()


def test_project_config_cannot_change_git_policy(proj):
    (proj / ".localcode").mkdir()
    (proj / ".localcode" / "config.toml").write_text(
        f'[git]\nrun_hooks = true\ntrusted_repos = ["{proj}"]\n')
    c = load_config(proj, {})
    assert not c.git.run_hooks and not c.git.trusted_repos


def test_branches(repo):
    g = git(repo)
    for bad in ("-f", "a..b", "a b", "x.lock", "", "a/", "@{1}", "--orphan"):
        with pytest.raises(GitError):
            g.create_branch(bad)
    g.create_branch("fix/折扣")
    assert g.status()["branch"] == "fix/折扣"
    assert g.switch("main") == "main" and set(g.branches()) == {"main", "fix/折扣"}


def test_push_and_rejection(repo, tmp_path):
    g = git(repo)
    with pytest.raises(GitError, match="git remote add"):
        g.push()
    bare, other = tmp_path / "r.git", tmp_path / "other"
    sh(tmp_path, "init", "-q", "--bare", str(bare))
    sh(repo, "remote", "add", "origin", str(bare))
    assert "main" in g.push() and g.status()["upstream"] == "origin/main"
    sh(tmp_path, "clone", "-q", str(bare), str(other))
    (other / "o").write_text("1")
    sh(other, "add", ".")
    sh(other, "commit", "-qm", "theirs")
    sh(other, "push", "-q")
    (repo / "a.py").write_text("x = 5\n")
    g.commit(["a.py"], "mine")
    assert g.status()["ahead"] == 1
    with pytest.raises(GitError, match="pull --rebase"):  # never forces
        g.push()
    assert "theirs" in sh(bare, "log", "-1", "--format=%s", "main")


@pytest.mark.parametrize("url,expect", [
    ("https://tok3n@github.com/o/r.git", "https://github.com/o/r/compare/feat?expand=1"),
    ("git@github.com:o/r.git", "https://github.com/o/r/compare/feat?expand=1"),
    ("ssh://git@gitlab.corp.example:2222/g/s/r.git",
     "https://gitlab.corp.example/g/s/r/-/merge_requests/new?merge_request%5Bsource_branch%5D=feat"),
    ("/srv/r.git", "")])
def test_compare_url_and_redaction(repo, monkeypatch, url, expect):
    sh(repo, "remote", "add", "origin", url)
    g = git(repo)
    st = g.status() | {"branch": "feat", "upstream": "origin/feat"}
    monkeypatch.setattr(g, "status", lambda: st)
    assert g.compare_url() == expect and "tok3n" not in g.remote()[1]
    assert redact("fatal: https://u:pw@h/x") == "fatal: https://***@h/x"


def test_missing_identity(repo, tmp_path):
    (tmp_path / "gitconfig").write_text("")
    (repo / "a.py").write_text("x = 7\n")
    with pytest.raises(GitError, match="git config --global user.name"):
        git(repo).commit(["a.py"], "x")
    assert any(c.status == "fail" and "user.name" in c.hint for c in ops.check_git(repo, Config()))


def test_model_commit_always_asks_and_cannot_push(repo):
    (repo / "a.py").write_text("x = 2\n")
    ctx, tools, seen = Ctx(repo, Config()), git_tools(), []
    assert not any("push" in n for n in tools | default_tools())
    args = {"message": "m", "paths": ["a.py"]}
    p = Permissions("auto-edit", lambda t, d: seen.append(d) or "always")
    assert p.authorize(tools["git_commit"], args, ctx)[0]
    assert p.authorize(tools["git_commit"], args, ctx)[0] and len(seen) == 2
    assert "+x = 2" in seen[0] and "訊息:m" in seen[0]
    assert not Permissions("ask", auto_bash=True).authorize(tools["git_commit"], args, ctx)[0]
    quiet = Permissions("ask")
    quiet.auto_commit = True
    assert quiet.authorize(tools["git_commit"], args, ctx)[0]
    assert not Permissions("plan", lambda *_: "y").authorize(tools["git_commit"], args, ctx)[0]
    ok, why = p.authorize(tools["git_commit"], {"message": "m", "paths": ["nope"]}, ctx)
    assert not ok and len(seen) == 2 and "沒有可提交" in why


def test_web_git_flow(repo, web, tmp_path):  # noqa: F811
    sh(tmp_path, "init", "-q", "--bare", "r.git")
    sh(repo, "remote", "add", "origin", str(tmp_path / "r.git"))
    w = web([reply(call("edit_file", {"path": "a.py", "old_string": "1", "new_string": "2"})),
             reply(content="改好"), reply(content="```\nFix a\n```")], mode="auto-edit")
    assert "git_commit" in w.app.agent.tools
    w.post("message", text="x")
    w.idle()
    g = w.req("GET", "/api/git")[1]
    assert [(f["path"], f["undo"]) for f in g["files"]] == [("a.py", True)]
    assert "+x = 2" in w.req("GET", "/api/git/diff?path=a.py")[1]["diff"]
    w.post("git/message", paths=["a.py"])
    w.idle()
    assert [e["text"] for _, e in w.app.events if e["type"] == "commit_message"] == ["Fix a"]
    assert w.post("git/branch", name="fix/a")[0] == 200 and w.post("git/branch", name="-f")[0] == 400
    assert w.post("git/commit", paths=["a.py"], message="")[0] == 400
    assert w.post("git/commit", paths="a.py", message="x")[0] == 400
    assert w.post("git/commit", paths=["a.py"], message="Fix a")[0] == 200
    assert w.post("git/push")[0] == 200
    g = w.req("GET", "/api/git")[1]
    assert g["files"] == [] and g["branch"] == "fix/a" and g["log"][0]["subject"] == "Fix a"
    assert "Fix a" in sh(tmp_path / "r.git", "log", "-1", "--format=%s", "fix/a")
    w.app.busy = "turn"
    assert w.post("git/commit", paths=["a.py"], message="x")[0] == 409
    w.app.busy = ""


def test_works_without_git(proj, web, monkeypatch):  # noqa: F811
    real = shutil.which
    monkeypatch.setattr(shutil, "which", lambda n, **k: None if n == "git" else real(n, **k))
    w = web()
    assert w.req("GET", "/api/git")[1] == {"repo": False} and "git_commit" not in w.app.agent.tools
    assert os.path.isdir(proj)


def test_many_files_few_git_calls(repo, monkeypatch):
    for i in range(30):
        (repo / f"f{i}.py").write_text("x\n")
    g = git(repo)
    n = []
    real = Git._run
    monkeypatch.setattr(Git, "_run", lambda self, *a, **k: (n.append(a[0]), real(self, *a, **k))[1])
    g.describe_commit([f"f{i}.py" for i in range(30)], "m")
    assert len(n) < 40, len(n)



def test_web_commit_warns_about_secrets(repo, web):  # noqa: F811
    (repo / "a.py").write_text("key = 'ghp_abcdefghijklmnopqrstuvwxyz123456'\n")
    w = web()
    status, body = w.post("git/commit", paths=["a.py"], message="m")
    assert status == 409 and "密鑰" in json.dumps(body, ensure_ascii=False)
    assert w.post("git/commit", paths=["a.py"], message="m", force=True)[0] == 200



def test_unexpected_error_is_json(web, monkeypatch):  # noqa: F811
    w = web()
    monkeypatch.setattr(w.app, "git_state", lambda: 1 / 0)
    status, body = w.req("GET", "/api/git")
    assert status == 500 and "error" in body



def test_signing_failure_has_a_hint(repo, tmp_path):
    (tmp_path / "gitconfig").write_text(
        "[user]\nname=T\nemail=t@example.com\nsigningkey=NOPE\n[commit]\ngpgsign=true\n"
        "[gpg]\nprogram=/bin/false\n")
    (repo / "a.py").write_text("x = 2\n")
    with pytest.raises(GitError, match="簽章失敗"):
        git(repo).commit(["a.py"], "m")
    assert sh(repo, "status", "--short").strip()
