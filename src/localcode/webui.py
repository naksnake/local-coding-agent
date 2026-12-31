"""Browser UI: a loopback-only HTTP server around the same Agent, permissions and sandbox.

Security model: binds 127.0.0.1 only; every API call needs a random per-run token sent as a
header (so other web sites cannot use it: no cookies, no CORS); Host is checked against DNS
rebinding; the page has a strict CSP and renders all model output as text nodes.
"""

from __future__ import annotations

import hmac
import json
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .agent import Ui
from .config import Config
from .gitrepo import Git, GitError, git_tools
from .llm import LLMClient, LLMError, OpenAICompatClient
from .models import ModelError, ModelManager
from .net import clean_ctrl, visible
from .paths import IGNORE_DIRS, is_sensitive
from .rag import RagError, list_files
from .runtime import build_agent
from .sandbox import default_runner
from .session import Session
from .tools import ToolError, unified

TOKEN_HEADER = "X-Localcode-Token"
MAX_BODY = 1_000_000
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
       "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status, self.extra = status, extra


class CancellableClient(LLMClient):
    """Runs the request on a helper thread so Stop works even while the server is still
    processing the prompt. The abandoned request closes at its next streamed line."""

    def __init__(self, inner: LLMClient, cancel: threading.Event):
        self.inner, self.cancel = inner, cancel

    def chat(self, messages, tools=None, on_token=None):
        out: queue.Queue = queue.Queue()
        gone = threading.Event()

        def emit(text: str) -> None:
            if gone.is_set():
                raise LLMError("aborted")
            out.put(("token", text))

        emit.aborted = gone.is_set

        def run() -> None:
            try:
                out.put(("done", self.inner.chat(messages, tools, emit)))
            except Exception as e:
                out.put(("error", e))

        threading.Thread(target=run, daemon=True).start()
        while True:
            if self.cancel.is_set():
                gone.set()
                raise KeyboardInterrupt
            try:
                kind, value = out.get(timeout=0.1)
            except queue.Empty:
                continue
            if kind == "token":
                if on_token:
                    on_token(value)
            elif kind == "error":
                raise value
            else:
                return value

    def embed(self, texts):
        return self.inner.embed(texts)


class WebUi(Ui):
    def __init__(self, emit, cancel: threading.Event):
        self.emit, self.cancel = emit, cancel

    def _check(self) -> None:
        if self.cancel.is_set():
            raise KeyboardInterrupt

    def token(self, s):
        self.emit({"type": "token", "text": clean_ctrl(s)})

    def info(self, s):
        self.emit({"type": "info", "text": clean_ctrl(s)})

    def warn(self, s):
        self.emit({"type": "warn", "text": clean_ctrl(s)})

    def retract(self):
        self.emit({"type": "retract"})

    def tool_start(self, name, args, id=""):
        self._check()
        self.emit({"type": "tool_start", "id": id, "name": name, "args": args})

    def tool_result(self, name, text, id=""):
        self.emit({"type": "tool_result", "id": id, "name": name, "text": clean_ctrl(text)})


class WebApp:
    """Application state. One job (turn, compaction, model switch) runs at a time."""

    def __init__(self, root: Path, cfg: Config, session: Session, messages: list[dict],
                 client: LLMClient | None = None, runner=default_runner):
        self.root, self.cfg = root, cfg
        self.cond = threading.Condition()
        self.cancel = threading.Event()
        self.events: list[tuple[int, dict]] = []
        self.seq = self.job_start = self.prev_start = 0
        self.busy = ""
        self.pending: dict | None = None
        self.answer: str | None = None
        self.git = Git(root, cfg)
        self._files: tuple[float, list[str]] = (0.0, [])

        def cancellable_runner(argv, *a, **kw):
            # clean-up must still work after Stop, so `docker rm` is never cancelled
            stop = None if argv[:2] == ["docker", "rm"] else self.cancel.is_set
            return runner(argv, *a, **kw, cancelled=stop)

        self.agent = build_agent(
            root, cfg, WebUi(self.emit, self.cancel), self.confirm, session, messages,
            show=lambda d: self.emit({"type": "diff", "text": visible(d)}),
            client=CancellableClient(client or OpenAICompatClient(cfg), self.cancel),
            runner=cancellable_runner)
        self.history = list(messages)
        self.docker_ok = cfg.sandbox.mode == "host" or self.agent.ctx.sandbox.available()

    # ---- events --------------------------------------------------------------------
    def emit(self, event: dict) -> None:
        with self.cond:
            self.seq += 1
            self.events.append((self.seq, event))
            self.cond.notify_all()

    def wait_events(self, after: int, timeout: float) -> list[tuple[int, dict]]:
        with self.cond:
            if self.seq <= after:
                self.cond.wait(timeout)
            if after < (self.events[0][0] - 1 if self.events else self.seq) or after > self.seq:
                return [(self.seq, {"type": "reload"})]  # missed too much: fetch state again
            return [e for e in self.events if e[0] > after]

    # ---- permission prompts ----------------------------------------------------------
    def confirm(self, title: str, detail: str) -> str:
        with self.cond:
            self.answer = None
            self.pending = {"id": secrets.token_hex(8), "title": visible(title),
                            "detail": visible(detail)}
            self.emit({"type": "permission", **self.pending})
            try:
                while self.answer is None:
                    if self.cancel.is_set():
                        self.answer = "n"
                        raise KeyboardInterrupt
                    self.cond.wait(0.2)
                return self.answer
            finally:
                self.emit({"type": "permission_done", "id": self.pending["id"],
                           "answer": self.answer or "n"})
                self.pending = None

    def reply(self, prompt_id: str, answer: str) -> None:
        with self.cond:
            if not self.pending or self.pending["id"] != prompt_id:
                raise ApiError(409, "這個確認已經處理過了")
            if answer not in ("y", "n", "always"):
                raise ApiError(400, "answer 必須是 y / n / always")
            self.answer = answer
            self.cond.notify_all()

    # ---- jobs ------------------------------------------------------------------------
    def _begin(self, kind: str) -> None:
        with self.cond:
            if self.busy:
                raise ApiError(409, "目前有工作進行中,請等待或按停止")
            self.busy = kind
            self.cancel.clear()
            self.history = list(self.agent.messages)
            # keep the previous job's events for slow clients, drop anything older
            self.prev_start, self.job_start = self.job_start, self.seq
            self.events = [e for e in self.events if e[0] > self.prev_start]

    def _finish(self, status: str, text: str = "") -> None:
        with self.cond:
            self.history = list(self.agent.messages)
            kind, self.busy = self.busy, ""
            self.emit({"type": "done", "kind": kind, "status": status, "text": text})

    def _job(self, kind: str, work) -> None:
        self._begin(kind)

        def run() -> None:
            status, text = "error", "內部錯誤"
            try:
                status, text = work()
            except KeyboardInterrupt:
                status, text = "interrupted", ""
            except (LLMError, ModelError, GitError) as e:
                text = str(e)
            except Exception as e:
                text = f"{type(e).__name__}: {e}"
            finally:
                self._finish(status, text)

        threading.Thread(target=run, daemon=True).start()

    def send(self, text: str) -> None:
        text = text.strip()
        if not text:
            raise ApiError(400, "訊息是空的")

        def work():
            self.emit({"type": "user", "text": text})
            res = self.agent.run_turn(text)
            return res.status, "" if res.status in ("ok", "length") else res.text

        self._job("turn", work)

    def compact(self) -> None:
        def work():
            self.agent.compact()
            return "ok", "對話已壓縮"

        self._job("compact", work)

    def use_model(self, model_id: str) -> None:
        def work():
            from .hw import detect

            mgr = ModelManager(self.cfg, say=self.agent.ui.info)
            return "ok", mgr.use(model_id, hw=detect(mgr.dir))

        self._job("model", work)

    def stop(self) -> None:
        with self.cond:
            if self.busy != "model":  # switching rolls back by itself; do not leave it half done
                self.cancel.set()
            self.cond.notify_all()

    def shutdown(self) -> None:
        self.cancel.set()
        self.agent.ctx.indexer.stop()

    # ---- everything else -------------------------------------------------------------
    def open_session(self, session_id: str | None) -> None:
        self._begin("session")
        try:
            if session_id:
                if session_id not in {s["id"] for s in Session.list(self.root)}:
                    raise ApiError(404, "找不到 session")
                s = Session.open(session_id, self.root)
                self.agent.switch_session(s, s.load())
            else:
                self.agent.reset(Session.new(self.root))
        finally:
            with self.cond:
                self.history = list(self.agent.messages)
                self.busy = ""
                self.job_start = self.seq
            self.emit({"type": "reload"})

    def set_mode(self, mode: str) -> None:
        if mode not in ("ask", "auto-edit", "plan"):
            raise ApiError(400, "未知模式")
        self.agent.perms.mode = mode
        self.emit({"type": "status"})

    def set_net(self, mode: str) -> None:
        if mode not in ("off", "ask", "allowlist"):
            raise ApiError(400, "未知聯網模式")
        with self.cond:
            if self.busy:
                raise ApiError(409, "目前有工作進行中")
            self.agent.set_net_mode(mode)
        self.emit({"type": "status"})

    def build_index(self, rebuild: bool) -> None:
        self.agent.ctx.indexer.submit(rebuild=rebuild)
        self.emit({"type": "status"})

    def changes(self) -> list[dict]:
        out = []
        for p, before in list(self.agent.ctx.originals.items()):
            try:
                after = p.read_bytes() if p.is_file() else None
            except OSError:
                continue
            if after == before:
                continue
            rel = p.relative_to(self.agent.ctx.index.root).as_posix()
            diff = unified((before or b"").decode(errors="replace"),
                           (after or b"").decode(errors="replace"), rel, 2000)
            body = [ln for ln in diff.splitlines()[2:]]
            out.append({"path": rel, "diff": visible(diff),
                        "status": "new" if before is None else "deleted" if after is None
                        else "modified",
                        "added": sum(ln.startswith("+") for ln in body),
                        "removed": sum(ln.startswith("-") for ln in body)})
        return sorted(out, key=lambda c: c["path"])

    def revert(self, rel: str) -> None:
        """Restore a file to what it was before this server first wrote it."""
        self._begin("revert")
        try:
            ctx = self.agent.ctx
            p = ctx.writable(rel)
            if p not in ctx.originals:
                raise ApiError(404, "這個檔案沒有可還原的版本")
            before = ctx.originals[p]
            if before is None:
                p.unlink(missing_ok=True)
            else:
                p.write_bytes(before)
            for cb in ctx.on_write:
                cb(p)
        except ToolError as e:
            raise ApiError(400, str(e)) from None
        finally:
            with self.cond:
                self.busy = ""
        self.emit({"type": "status"})

    # ---- git -----------------------------------------------------------------------------
    def git_state(self) -> dict:
        if not self.git.is_repo():
            return {"repo": False}
        try:
            st = self.git.status()
            undo = {c["path"] for c in self.changes()}
            for f in st["files"]:
                f["undo"] = f["path"] in undo
            try:
                remote = self.git.remote()[1]
            except GitError:
                remote = ""
            return st | {"repo": True, "log": self.git.log(8), "branches": self.git.branches(),
                         "remote": remote, "compare": self.git.compare_url(st)}
        except GitError as e:
            return {"repo": True, "error": str(e), "files": []}

    def git_action(self, work) -> dict:
        """Run a user-triggered git command; never at the same time as a turn."""
        self._begin("git")
        try:
            return {"ok": True, "text": work()}
        except GitError as e:
            raise ApiError(400, str(e)) from None
        finally:
            with self.cond:
                self.busy = ""
            self.emit({"type": "status"})

    def git_commit(self, paths: list[str], message: str, force: bool) -> str:
        if not force and (warnings := self.git.secret_warnings(paths)):
            raise ApiError(409, "提交內容可能含有密鑰", warnings=warnings)
        return "已提交 " + self.git.commit(paths, message)

    def git_init(self) -> str:
        text = self.git.init()
        self.agent.tools.update(git_tools())
        return text

    def git_switch(self, name: str) -> str:
        self.git.switch(name)
        if self.agent.ctx.index.exists():
            self.agent.ctx.indexer.submit()
        return f"目前分支:{name}"

    def git_message(self, paths: list[str]) -> None:
        def work():
            text = self.git.suggest_message(self.agent.client, paths)
            self.emit({"type": "commit_message", "text": text})
            return "ok", ""

        self._job("message", work)

    def files(self, q: str) -> list[str]:
        when, names = self._files
        if time.monotonic() - when > 5:
            try:
                names = [f for f in list_files(self.root)
                         if not is_sensitive(f) and not IGNORE_DIRS & set(Path(f).parts)]
            except RagError:
                names = []
            self._files = (time.monotonic(), names)
        q = q.lower()
        hits = [f for f in names if q in f.lower()]
        return sorted(hits, key=lambda f: (q not in f.rsplit("/", 1)[-1].lower(), len(f), f))[:12]

    def status(self) -> dict:
        ctx, agent = self.agent.ctx, self.agent
        try:
            index = ctx.index.status()
        except (RagError, OSError) as e:
            index = str(e)
        return {"project": self.root.name, "root": str(self.root), "mode": agent.perms.mode,
                "net": ctx.net.mode, "tainted": ctx.net.tainted, "todos": list(ctx.todos),
                "tokens": agent.last_usage.get("total_tokens") or agent.token_estimate(),
                "context_tokens": self.cfg.context_tokens, "backend": self.cfg.backend,
                "sandbox": self.cfg.sandbox.mode, "docker_ok": self.docker_ok,
                "index": index, "index_built": ctx.index.exists(),
                "index_busy": ctx.indexer.busy(), "index_message": ctx.indexer.message,
                "busy": self.busy, "session": agent.session.id if agent.session else ""}

    def state(self) -> dict:
        mgr = ModelManager(self.cfg, catalog={})
        extra = {"sessions": Session.list(self.root), "changes": self.changes(),
                 "model": mgr.state().get("chat") or self.cfg.chat.model,
                 "models": [i for i, r in mgr.registry().items() if r.get("role") == "chat"]}
        with self.cond:
            # While a turn runs, history is the state before it and its events are replayed.
            running = self.busy in ("turn", "compact", "model", "message")
            return self.status() | extra | {
                "messages": render_history(self.history), "pending": self.pending,
                "seq": self.job_start if running else self.seq}


def render_history(messages: list[dict]) -> list[dict]:
    """Stored chat messages as UI items: user / assistant text and tool calls with results."""
    items: list[dict] = []
    tools: dict[str, dict] = {}
    for m in messages:
        text = clean_ctrl(str(m.get("content") or ""))
        if m["role"] == "tool":
            if m.get("tool_call_id") in tools:
                tools[m["tool_call_id"]]["text"] = text
        elif m["role"] == "user" and text.startswith("<tool_response"):
            items.append({"type": "tool", "name": "tool", "args": {}, "text": text})
        else:
            if text:
                items.append({"type": m["role"], "text": text})
            for c in m.get("tool_calls") or []:
                try:
                    args = json.loads(c["function"]["arguments"])
                except ValueError:
                    args = {}
                item = {"type": "tool", "name": c["function"]["name"], "args": args, "text": ""}
                tools[c["id"]] = item
                items.append(item)
    return items


# ---- HTTP ------------------------------------------------------------------------------
class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, app: WebApp, port: int):
        super().__init__(("127.0.0.1", port), Handler)
        self.app = app
        self.token = secrets.token_urlsafe(32)
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}

    @property
    def url(self) -> str:
        # In the fragment the token is never sent in a request line, log or Referer.
        return f"http://127.0.0.1:{self.server_port}/#token={self.token}"


class Handler(BaseHTTPRequestHandler):
    server: Server
    timeout = 60

    def log_message(self, *args) -> None: ...

    def _headers(self, status: int, ctype: str, length: int | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        if length is not None:
            self.send_header("Content-Length", str(length))
        for k, v in (("Content-Security-Policy", CSP), ("X-Content-Type-Options", "nosniff"),
                     ("Referrer-Policy", "no-referrer"), ("Cache-Control", "no-store"),
                     ("Cross-Origin-Resource-Policy", "same-origin")):
            self.send_header(k, v)
        self.end_headers()

    def _json(self, data, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self._headers(status, "application/json", len(body))
        self.wfile.write(body)

    def _guard(self, api: bool) -> None:
        if self.headers.get("Host", "").lower() not in self.server.hosts:
            raise ApiError(403, "bad host")
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc.lower() not in self.server.hosts:
            raise ApiError(403, "bad origin")
        if api and not hmac.compare_digest(self.headers.get(TOKEN_HEADER, "").encode(),
                                           self.server.token.encode()):
            raise ApiError(401, "權杖無效,請用啟動時印出的網址重新開啟")

    def _run(self, fn) -> None:
        try:
            fn()
        except ApiError as e:
            self._json({"error": str(e), **e.extra}, e.status)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception as e:  # a bug must reach the page as a message, not a dropped connection
            try:
                self._json({"error": f"內部錯誤:{type(e).__name__}: {e}"}, 500)
            except OSError:
                pass

    def do_GET(self) -> None:
        self._run(self._get)

    def do_POST(self) -> None:
        self._run(self._post)

    def _get(self) -> None:
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        app = self.server.app
        if url.path in STATIC:
            self._guard(api=False)
            name, ctype = STATIC[url.path]
            body = (Path(__file__).parent / "static" / name).read_bytes()
            self._headers(200, ctype, len(body))
            self.wfile.write(body)
            return
        self._guard(api=True)
        if url.path == "/api/state":
            self._json(app.state())
        elif url.path == "/api/status":
            self._json(app.status() | {"changes": app.changes()})
        elif url.path == "/api/git":
            self._json(app.git_state())
        elif url.path == "/api/git/diff":
            try:
                self._json({"diff": visible(app.git.diff([q.get("path", "")])),
                            "warnings": app.git.secret_warnings([q.get("path", "")])})
            except GitError as e:
                raise ApiError(400, str(e)) from None
        elif url.path == "/api/files":
            self._json(app.files(q.get("q", "")))
        elif url.path == "/api/events":
            self._events(int(q["after"]) if q.get("after", "").isdigit() else 0)
        else:
            raise ApiError(404, "not found")

    def _events(self, after: int) -> None:
        self._headers(200, "application/x-ndjson")
        while True:
            batch = self.server.app.wait_events(after, 15)
            lines = [json.dumps({"seq": s, **e}, ensure_ascii=False) for s, e in batch]
            self.wfile.write(("\n".join(lines) + "\n").encode())  # blank line = heartbeat
            self.wfile.flush()
            if batch:
                after = batch[-1][0]

    def _post(self) -> None:
        self._guard(api=True)
        size = self.headers.get("Content-Length", "")
        if not size.isdigit() or int(size) > MAX_BODY:
            raise ApiError(413, "內容過大")
        try:
            data = json.loads(self.rfile.read(int(size)) or b"{}")
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise ApiError(400, "需要 JSON 物件")
        app, path = self.server.app, urlsplit(self.path).path
        get = lambda k: str(data.get(k) or "")  # noqa: E731
        raw = data.get("paths")
        paths = [str(p) for p in raw] if isinstance(raw, list) else []
        routes = {
            "/api/message": lambda: app.send(get("text")),
            "/api/permission": lambda: app.reply(get("id"), get("answer")),
            "/api/stop": app.stop,
            "/api/compact": app.compact,
            "/api/session": lambda: app.open_session(get("id") or None),
            "/api/mode": lambda: app.set_mode(get("mode")),
            "/api/net": lambda: app.set_net(get("mode")),
            "/api/model": lambda: app.use_model(get("id")),
            "/api/index": lambda: app.build_index(bool(data.get("rebuild"))),
            "/api/revert": lambda: app.revert(get("path")),
            "/api/git/init": lambda: app.git_action(app.git_init),
            "/api/git/commit": lambda: app.git_action(
                lambda: app.git_commit(paths, get("message"), data.get("force") is True)),
            "/api/git/branch": lambda: app.git_action(lambda: app.git_switch(get("name"))),
            "/api/git/push": lambda: app.git_action(app.git.push),
            "/api/git/message": lambda: app.git_message(paths),
        }
        if path not in routes:
            raise ApiError(404, "not found")
        self._json(routes[path]() or {"ok": True})


def serve(app: WebApp, port: int) -> Server:
    return Server(app, port)
