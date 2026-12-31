import http.client
import json
import threading
import time
from pathlib import Path

import pytest
from conftest import FakeClient, call, reply

import localcode.webui as webui
from localcode.config import Config
from localcode.llm import ChatResponse
from localcode.session import Session
from localcode.webui import TOKEN_HEADER, WebApp, serve


class Web:
    def __init__(self, proj, script=(), client=None, mode="ask"):
        def runner(argv, timeout=None, cwd=None, env=None, cancelled=None):
            if argv[1] == "exec":
                while cancelled and not cancelled() and "sleep" in argv[-1]:
                    time.sleep(0.01)
                if cancelled():
                    raise KeyboardInterrupt
                return 0, "ran\n"
            self.docker.append(argv[1])
            return 0, "true"

        self.docker = []
        self.app = WebApp(proj, Config(mode=mode), Session.new(proj), [],
                          client or FakeClient(script), runner)
        self.server = serve(self.app, 0)
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def req(self, method, path, body=None, headers=None, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        h = {TOKEN_HEADER: self.server.token} | (headers or {})
        c.request(method, path, json.dumps(body) if body is not None else None,
                  {k: v for k, v in h.items() if v is not None})
        r = c.getresponse()
        data = r.read()
        return (r.status, data, dict(r.headers)) if raw else (r.status, json.loads(data))

    def post(self, route, **body):
        return self.req("POST", "/api/" + route, body)

    def state(self):
        return self.req("GET", "/api/state")[1]

    def until(self, cond, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return
            time.sleep(0.01)
        raise AssertionError("timed out")

    def idle(self):
        self.until(lambda: not self.app.busy)

    def types(self):
        return [e["type"] for _, e in self.app.events]


@pytest.fixture
def web(proj):
    made = []

    def _make(*a, **kw):
        made.append(Web(proj, *a, **kw))
        return made[-1]

    yield _make
    for w in made:
        w.app.shutdown()
        w.server.shutdown()
        w.server.server_close()


# ---- access control -------------------------------------------------------------------
@pytest.mark.parametrize("path", ["/api/state", "/api/events?after=0", "/api/files?q=", "/api/status"])
def test_api_needs_token(web, path):
    w = web()
    for bad in (None, "", "wrong", "é"):
        assert w.req("GET", path, headers={TOKEN_HEADER: bad and bad.encode("latin-1").decode(
            "latin-1")})[0] == 401
    assert w.req("POST", "/api/message", {"text": "x"}, {TOKEN_HEADER: None})[0] == 401
    assert not w.app.busy


def test_host_and_origin_checked(web):
    w = web()
    port = w.server.server_port
    assert w.req("GET", "/", headers={"Host": "evil.test"})[0] == 403  # DNS rebinding
    assert w.req("GET", "/api/state", headers={"Host": f"evil.test:{port}"})[0] == 403
    for origin in ("https://evil.test", "null", f"http://127.0.0.1:{port + 1}"):
        assert w.req("POST", "/api/mode", {"mode": "auto-edit"}, {"Origin": origin})[0] == 403
    assert w.app.agent.perms.mode == "ask"
    ok = {"Origin": f"http://127.0.0.1:{port}"}
    assert w.req("POST", "/api/mode", {"mode": "plan"}, ok)[0] == 200


def test_binds_loopback_and_static_is_locked_down(web):
    w = web()
    assert w.server.server_address[0] == "127.0.0.1"
    status, body, headers = w.req("GET", "/", headers={TOKEN_HEADER: None}, raw=True)
    assert status == 200 and w.server.token.encode() not in body
    csp = headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "unsafe" not in csp
    assert "Access-Control-Allow-Origin" not in headers and "Set-Cookie" not in headers
    for path in ("/../config.py", "/static/app.js", "/%2e%2e/webui.py", "/api/nope"):
        assert w.req("GET", path)[0] == 404
    assert "#token=" in w.server.url and "?" not in w.server.url


def test_frontend_never_uses_html_injection():
    js = (Path(webui.__file__).parent / "static" / "app.js").read_text()
    code = "\n".join(ln for ln in js.splitlines() if not ln.strip().startswith("//"))
    for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert bad not in code
    html = (Path(webui.__file__).parent / "static" / "index.html").read_text()
    assert "http://" not in html and "https://" not in html  # works offline, no CDN


def test_bad_bodies(web):
    w = web()
    assert w.req("POST", "/api/message", [1])[0] == 400
    assert w.post("message", text="  ")[0] == 400
    assert w.req("POST", "/api/message", None, {"Content-Length": "99999999"})[0] == 413
    assert w.post("mode", mode="yolo")[0] == 400 and w.post("net", mode="x")[0] == 400


# ---- conversation ------------------------------------------------------------------------
def test_turn_permission_changes_and_revert(web, proj):
    (proj / "a.txt").write_text("old\n")
    w = web([reply(call("edit_file", {"path": "a.txt", "old_string": "old", "new_string": "new"}),
                   call("write_file", {"path": "n.txt", "content": "n"})), reply(content="完成")])
    assert w.post("message", text="改檔")[0] == 200
    w.until(lambda: w.app.pending)
    s = w.state()
    assert s["busy"] == "turn" and "+new" in s["pending"]["detail"] and s["messages"] == []
    assert w.post("message", text="again")[0] == 409
    assert w.post("permission", id="bogus", answer="y")[0] == 409
    first = s["pending"]["id"]
    assert w.post("permission", id=first, answer="maybe")[0] == 400
    assert (proj / "a.txt").read_text() == "old\n"
    assert w.post("permission", id=first, answer="y")[0] == 200
    w.until(lambda: w.app.pending and w.app.pending["id"] != first)
    assert w.post("permission", id=first, answer="y")[0] == 409  # a stale click approves nothing
    w.post("permission", id=w.app.pending["id"], answer="y")
    w.idle()
    s = w.state()
    assert [m["type"] for m in s["messages"]] == ["user", "tool", "tool", "assistant"]
    assert s["sessions"][0]["title"] == "改檔"
    assert {(c["path"], c["status"]) for c in s["changes"]} == {("a.txt", "modified"),
                                                               ("n.txt", "new")}
    assert w.post("revert", path="a.txt")[0] == 200 and w.post("revert", path="n.txt")[0] == 200
    assert (proj / "a.txt").read_text() == "old\n" and not (proj / "n.txt").exists()
    assert w.state()["changes"] == []
    assert w.post("revert", path="../x")[0] == 400 and w.post("revert", path=".git/x")[0] == 400


def test_event_replay_and_reload(web):
    w = web([reply(content="一"), reply(content="二"), reply(content="三")])
    w.post("message", text="1")
    w.idle()
    assert w.types() == ["user", "token", "done"]
    seen = w.app.wait_events(1, 0)
    assert [e["type"] for _, e in seen] == ["token", "done"]
    for t in ("2", "3"):
        w.post("message", text=t)
        w.idle()
    assert w.app.wait_events(0, 0)[0][1]["type"] == "reload"  # too far behind
    assert w.app.wait_events(9999, 0)[0][1]["type"] == "reload"  # server was restarted
    assert w.app.wait_events(w.app.seq, 0) == []


def test_stop_while_model_is_silent(web):
    release = threading.Event()

    class Slow(FakeClient):
        def chat(self, *a, **k):
            release.wait(10)
            return ChatResponse(content="late")

    w = web(client=Slow([]))
    w.post("message", text="hi")
    time.sleep(0.05)
    start = time.time()
    w.post("stop")
    w.idle()
    release.set()
    assert time.time() - start < 1 and w.app.events[-1][1]["status"] == "interrupted"
    assert w.state()["messages"][-1]["text"] == "[interrupted by user]"


def test_stop_during_prompt_and_command(web):
    script = [reply(call("bash", {"command": "sleep 99"})), reply(content="next")]
    w = web(list(script))
    w.post("message", text="run")
    w.until(lambda: w.app.pending)
    w.post("stop")
    w.idle()
    assert w.app.pending is None and "exec" not in w.docker
    w.app.agent.client.inner.script = list(script)
    w.post("message", text="run")
    w.until(lambda: w.app.pending)
    w.post("permission", id=w.app.pending["id"], answer="y")
    w.until(lambda: "run" in w.docker)
    time.sleep(0.05)
    w.post("stop")
    w.idle()
    assert w.docker[-1] == "rm"  # the container (and the command in it) is gone
    w.app.agent.client.inner.script = [reply(content="fine")]
    w.post("message", text="again")
    w.idle()
    assert w.app.events[-1][1]["status"] == "ok"


def test_sessions_are_limited_to_this_project(web, proj, tmp_path):
    other = Session.new(tmp_path)
    other.append([{"role": "user", "content": "private"}])
    w = web([reply(content="hi")])
    w.post("message", text="mine")
    w.idle()
    mine = w.app.agent.session.id
    assert [s["title"] for s in w.state()["sessions"]] == ["mine"]
    assert w.post("session", id=other.id)[0] == 404 and w.post("session", id="../x")[0] == 404
    assert w.post("session")[0] == 200 and w.state()["messages"] == []
    assert w.post("session", id=mine)[0] == 200
    assert [m["text"] for m in w.state()["messages"]] == ["mine", "hi"]


def test_files_hide_sensitive_and_control_chars_visible(web, proj):
    for n in ("main.py", "id_rsa", "x.pem"):
        (proj / n).write_text("x")
    w = web([reply(call("bash", {"command": "echo hi\r\x1b[2K rm"})), reply(content="ok")])
    assert w.req("GET", "/api/files?q=")[1] == ["main.py"]
    w.post("message", text="x")
    w.until(lambda: w.app.pending)
    assert "\\x1b" in w.app.pending["detail"] and "\r" not in w.app.pending["detail"]
    w.post("permission", id=w.app.pending["id"], answer="n")
    w.idle()
    assert "denied" in w.state()["messages"][1]["text"]


def test_auto_edit_shows_diff_and_error_is_reported(web, proj):
    w = web([reply(call("write_file", {"path": "a", "content": "x"})), reply(content="ok")],
            mode="auto-edit")
    w.post("message", text="x")
    w.idle()
    assert "diff" in w.types() and "permission" not in w.types()

    def boom(*a, **k):
        raise RuntimeError("bug")

    w.app.agent.client.inner.chat = boom
    w.post("message", text="x")
    w.idle()
    assert w.app.events[-1][1]["status"] == "error" and "bug" in w.app.events[-1][1]["text"]
