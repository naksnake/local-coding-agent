from localcode.config import Config
from localcode.permissions import Permissions
from localcode.tools import Bash, Ctx, EditFile, ReadFile, WriteFile


def run(perms, tool, args, proj):
    return perms.authorize(tool, args, Ctx(proj, Config()))


def test_read_always_allowed(proj):
    assert run(Permissions("plan"), ReadFile(), {"path": "x"}, proj)[0]


def test_plan_blocks_writes_and_bash(proj):
    p = Permissions("plan", lambda *_: "y")
    assert not run(p, WriteFile(), {"path": "a", "content": "x"}, proj)[0]
    assert not run(p, Bash(), {"command": "ls"}, proj)[0]


def test_ask_prompts_and_denies(proj):
    seen = []
    p = Permissions("ask", lambda t, d: seen.append((t, d)) or "n")
    ok, why = run(p, WriteFile(), {"path": "a", "content": "x"}, proj)
    assert not ok and "denied" in why and "new file" in seen[0][1]


def test_always_is_per_command(proj):
    answers = iter(["always", "n"])
    p = Permissions("ask", lambda *_: next(answers))
    assert run(p, Bash(), {"command": "ls -la"}, proj)[0]
    assert run(p, Bash(), {"command": "ls src"}, proj)[0]  # same first word: no prompt
    assert not run(p, Bash(), {"command": "rm -rf x"}, proj)[0]  # different: prompted -> n


def test_auto_edit_writes_but_bash_asks(proj):
    asked = []
    p = Permissions("auto-edit", lambda t, d: asked.append(t) or "n")
    (proj / "f").write_text("a")
    assert run(p, EditFile(), {"path": "f", "old_string": "a", "new_string": "b"}, proj)[0]
    assert not run(p, Bash(), {"command": "ls"}, proj)[0] and asked == ["bash"]


def test_non_interactive_denies_unless_allowed(proj):
    assert not run(Permissions("auto-edit" if False else "ask"), Bash(), {"command": "ls"}, proj)[0]
    assert run(Permissions("auto-edit"), WriteFile(), {"path": "a", "content": "x"}, proj)[0]
    assert run(Permissions("ask", auto_bash=True), Bash(), {"command": "ls"}, proj)[0]


def test_failing_edit_never_prompts(proj):
    p = Permissions("ask", lambda *_: (_ for _ in ()).throw(AssertionError("prompted")))
    ok, why = run(p, EditFile(), {"path": "nope", "old_string": "a", "new_string": "b"}, proj)
    assert not ok and why.startswith("error")


def test_bash_sensitive_blocked(proj):
    ok, why = run(Permissions("ask", lambda *_: "y"), Bash(), {"command": "cat .env"}, proj)
    assert not ok and "sensitive" in why
