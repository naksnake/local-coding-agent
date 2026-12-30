import pytest

from localcode.paths import SENSITIVE_CMD_RE, PathError, is_sensitive, resolve_in_root


def test_inside_ok(proj):
    (proj / "a").mkdir()
    assert resolve_in_root(proj, "a/x.py") == proj.resolve() / "a" / "x.py"
    assert resolve_in_root(proj, str(proj / "a" / "x.py"))  # absolute inside root


@pytest.mark.parametrize("raw", ["../x", "a/../../x", "/etc/passwd", "~/x", "", "a\x00b"])
def test_escape_rejected(proj, raw):
    with pytest.raises(PathError):
        resolve_in_root(proj, raw)


def test_symlink_escape(proj, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "s.txt").write_text("x")
    (proj / "link").symlink_to(outside)
    (proj / "flink").symlink_to(outside / "s.txt")
    for raw in ("link/s.txt", "flink", "link/new.txt"):
        with pytest.raises(PathError):
            resolve_in_root(proj, raw)


def test_symlink_to_sensitive_inside(proj):
    (proj / ".env").write_text("K=1")
    (proj / "innocent").symlink_to(proj / ".env")
    with pytest.raises(PathError):
        resolve_in_root(proj, "innocent")


@pytest.mark.parametrize("name", [".env", ".env.local", "id_rsa", "k.pem", ".ssh/config"])
def test_sensitive_blocked(proj, name):
    assert is_sensitive(name)
    with pytest.raises(PathError):
        resolve_in_root(proj, name)


def test_sensitive_exceptions():
    assert not is_sensitive(".env.example") and not is_sensitive("id_rsa.pub")


@pytest.mark.parametrize("cmd,hit", [("cat .env", True), ("cat ~/.ssh/id_rsa", True),
                                     ("cat .env.example", False), ("python -m venv .venv", False),
                                     ("ls src", False)])
def test_cmd_regex(cmd, hit):
    assert bool(SENSITIVE_CMD_RE.search(cmd)) is hit
