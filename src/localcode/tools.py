"""Built-in tools. Kinds: read (auto-allowed), write / exec (need permission), meta (todo)."""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config
from .net import NetState
from .paths import (
    IGNORE_DIRS,
    SENSITIVE_CMD_RE,
    WRITE_PROTECTED_DIRS,
    PathError,
    is_sensitive,
    resolve_in_root,
)

MAX_READ_LINES = 2000
MAX_OUT = 20_000


class ToolError(Exception):
    pass


@dataclass
class Ctx:
    root: Path
    cfg: Config
    todos: list[dict] = field(default_factory=list)
    on_write: list = field(default_factory=list)  # callbacks(path) after a successful write
    sandbox: object = None  # localcode.sandbox.Sandbox; created lazily from cfg
    net: NetState | None = None  # web mode / approvals / taint
    index: object = None  # localcode.rag.Index
    indexer: object = None  # localcode.rag.BackgroundIndexer

    originals: dict[Path, bytes | None] = field(default_factory=dict)  # before our first write

    def record(self, p: Path) -> None:
        if p not in self.originals:
            self.originals[p] = p.read_bytes() if p.exists() else None

    def __post_init__(self):
        if self.net is None:
            self.net = NetState(self.cfg.network, self.cfg.network.mode)

    def get_sandbox(self):
        if self.sandbox is None:
            from .sandbox import make_sandbox
            self.sandbox = make_sandbox(self.cfg, self.root)
        return self.sandbox

    def path(self, raw: str, *, must_exist: bool = False) -> Path:
        try:
            p = resolve_in_root(self.root, raw)
        except PathError as e:
            raise ToolError(str(e)) from None
        if must_exist and not p.exists():
            raise ToolError(f"not found: {raw}")
        return p

    def writable(self, raw: str, *, must_exist: bool = False) -> Path:
        p = self.path(raw, must_exist=must_exist)
        rel = p.relative_to(os.path.realpath(self.root))
        if any(part.lower() in WRITE_PROTECTED_DIRS for part in rel.parts):
            raise ToolError(f"writing inside .git / .localcode is not allowed: {raw}")
        return p


def truncate(s: str, limit: int = MAX_OUT) -> str:
    if len(s) <= limit:
        return s
    h = limit // 2
    return f"{s[:h]}\n... [truncated {len(s) - limit} chars] ...\n{s[-h:]}"


def unified(old: str, new: str, name: str, max_lines: int = 200) -> str:
    d = list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                  f"a/{name}", f"b/{name}", lineterm=""))
    if len(d) > max_lines:
        d = [*d[:max_lines], f"... [{len(d) - max_lines} more diff lines]"]
    return "\n".join(d) or "(no changes)"


def _prop(t: str, desc: str) -> dict:
    return {"type": t, "description": desc}


class Tool:
    name = ""
    description = ""
    kind = "read"
    always_ask = False  # every call needs its own approval; "always" is not remembered
    properties: dict = {}
    required: list[str] = []

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": self.properties, "required": self.required}

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name,
                "description": self.description, "parameters": self.parameters}}

    def run(self, args: dict, ctx: Ctx) -> str:
        raise NotImplementedError

    def preview(self, args: dict, ctx: Ctx) -> str:
        return f"{self.name} {json.dumps(args, ensure_ascii=False)[:500]}"


def _read_text(p: Path, strict: bool = False) -> str:
    try:
        if p.stat().st_size > 10_000_000:
            raise ToolError("file larger than 10 MB; use grep")
        data = p.read_bytes()
    except OSError as e:
        raise ToolError(str(e)) from None
    if b"\x00" in data[:8192]:
        raise ToolError("binary file")
    try:
        return data.decode("utf-8", errors="strict" if strict else "replace")
    except UnicodeDecodeError:
        raise ToolError("file is not UTF-8; editing it would corrupt it") from None


class ReadFile(Tool):
    name = "read_file"
    description = "Read a text file with line numbers. Use start_line/end_line for large files."
    properties = {"path": _prop("string", "File path relative to project root"),
                  "start_line": _prop("integer", "First line (1-based, default 1)"),
                  "end_line": _prop("integer", "Last line inclusive (default start+1999)")}
    required = ["path"]

    def run(self, a, ctx):
        p = ctx.path(a["path"], must_exist=True)
        if not p.is_file():
            raise ToolError("not a file")
        lines = _read_text(p).splitlines()
        s = max(1, a.get("start_line") or 1)
        e = min(len(lines), a.get("end_line") or s + MAX_READ_LINES - 1, s + MAX_READ_LINES - 1)
        if s > max(len(lines), 1):
            raise ToolError(f"start_line beyond end of file ({len(lines)} lines)")
        body = "\n".join(f"{i}\t{lines[i - 1]}" for i in range(s, e + 1))
        tail = f"\n[showing {s}-{e} of {len(lines)} lines]" if (s > 1 or e < len(lines)) else ""
        return truncate(body) + tail


class WriteFile(Tool):
    name = "write_file"
    kind = "write"
    description = "Create or overwrite a file with the given content."
    properties = {"path": _prop("string", "File path relative to project root"),
                  "content": _prop("string", "Full file content")}
    required = ["path", "content"]

    def preview(self, a, ctx):
        p = ctx.writable(a["path"])
        if p.is_dir():
            raise ToolError("path is a directory")
        old = _read_text(p) if p.exists() else ""
        head = "" if p.exists() else f"(new file {a['path']})\n"
        return head + unified(old, a["content"], a["path"])

    def run(self, a, ctx):
        p = ctx.writable(a["path"])
        if p.is_dir():
            raise ToolError("path is a directory")
        ctx.record(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="") as f:
            f.write(a["content"])
        for cb in ctx.on_write:
            cb(p)
        return f"wrote {len(a['content'])} chars to {a['path']}"


class EditFile(Tool):
    name = "edit_file"
    kind = "write"
    description = ("Replace an exact, unique occurrence of old_string with new_string. "
                   "old_string must match exactly once (include surrounding context) "
                   "unless replace_all is true.")
    properties = {"path": _prop("string", "File path"),
                  "old_string": _prop("string", "Exact text to replace"),
                  "new_string": _prop("string", "Replacement text"),
                  "replace_all": _prop("boolean", "Replace every occurrence")}
    required = ["path", "old_string", "new_string"]

    def _apply(self, a, ctx) -> tuple[Path, str, str]:
        p = ctx.writable(a["path"], must_exist=True)
        if not p.is_file():
            raise ToolError("not a file")
        old, o, n = _read_text(p, strict=True), a["old_string"], a["new_string"]
        if "\r\n" in old and "\r" not in o and o not in old:  # models write plain \n
            o, n = o.replace("\n", "\r\n"), n.replace("\r\n", "\n").replace("\n", "\r\n")
        if not o:
            raise ToolError("old_string is empty; use write_file to create files")
        if o == n:
            raise ToolError("old_string and new_string are identical")
        cnt = old.count(o)
        if cnt == 0:
            raise ToolError("old_string not found (must match exactly, including whitespace)")
        if cnt > 1 and not a.get("replace_all"):
            raise ToolError(f"old_string matches {cnt} times; add more context or set replace_all")
        return p, old, old.replace(o, n) if a.get("replace_all") else old.replace(o, n, 1)

    def preview(self, a, ctx):
        _, old, new = self._apply(a, ctx)
        return unified(old, new, a["path"])

    def run(self, a, ctx):
        p, _, new = self._apply(a, ctx)
        ctx.record(p)
        with p.open("w", encoding="utf-8", newline="") as f:
            f.write(new)
        for cb in ctx.on_write:
            cb(p)
        return f"edited {a['path']}"


class ListDir(Tool):
    name = "list_dir"
    description = "List directory entries (dirs end with /)."
    properties = {"path": _prop("string", "Directory (default '.')")}

    def run(self, a, ctx):
        p = ctx.path(a.get("path") or ".", must_exist=True)
        if not p.is_dir():
            raise ToolError("not a directory")
        out = [e.name + ("/" if e.is_dir() else "") for e in sorted(p.iterdir())
               if not is_sensitive(e)]
        return "\n".join(out[:500]) or "(empty)"


def _inside(root: Path, p: Path) -> bool:
    try:
        return Path(os.path.realpath(p)).is_relative_to(Path(os.path.realpath(root)))
    except OSError:
        return False


class Glob(Tool):
    name = "glob"
    description = "Find files by glob pattern (e.g. 'src/**/*.py'). Returns up to 200 paths."
    properties = {"pattern": _prop("string", "Glob pattern"),
                  "path": _prop("string", "Base directory (default '.')")}
    required = ["pattern"]

    def run(self, a, ctx):
        base = ctx.path(a.get("path") or ".", must_exist=True)
        pat = a["pattern"]
        if pat.startswith("/") or ".." in Path(pat).parts:
            raise ToolError("pattern must be relative and must not contain '..'")
        out = []
        for p in sorted(base.glob(pat)):
            rel = p.relative_to(ctx.root)
            if (IGNORE_DIRS & set(rel.parts)) or is_sensitive(p) or not _inside(ctx.root, p):
                continue
            out.append(str(rel) + ("/" if p.is_dir() else ""))
            if len(out) >= 200:
                out.append("... [limit 200]")
                break
        return "\n".join(out) or "(no matches)"


class Grep(Tool):
    name = "grep"
    description = "Search file contents with a regex (ripgrep). Returns path:line:text."
    properties = {"pattern": _prop("string", "Regex"),
                  "path": _prop("string", "File or directory (default '.')"),
                  "glob": _prop("string", "Only files matching this glob, e.g. '*.py'"),
                  "ignore_case": _prop("boolean", "Case-insensitive"),
                  "max_results": _prop("integer", "Max lines (default 100)")}
    required = ["pattern"]

    def run(self, a, ctx):
        base = ctx.path(a.get("path") or ".", must_exist=True)
        limit = min(a.get("max_results") or 100, 500)
        pat = a["pattern"]
        try:
            rx = re.compile(pat, re.I if a.get("ignore_case") else 0)
        except re.error as e:
            raise ToolError(f"invalid regex: {e}") from None
        if shutil.which("rg"):
            cmd = ["rg", "--no-config", "--line-number", "--no-heading", "--with-filename", "--null", "--color",
                   "never", "--max-columns", "300"]
            if a.get("ignore_case"):
                cmd.append("-i")
            if a.get("glob"):
                cmd += ["--glob", a["glob"]]
            cmd += ["-e", pat, "--", str(base)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, errors="replace",
                                   timeout=30, cwd=ctx.root)
            except subprocess.TimeoutExpired:
                raise ToolError("grep timed out") from None
            if r.returncode == 2 and not r.stdout:
                raise ToolError(r.stderr.strip()[:300])
            # Filter on the result path: a caller's --glob can override rg's own exclusions.
            lines = []
            for ln in r.stdout.split("\n"):
                path, sep, rest = ln.partition("\0")
                if sep and not is_sensitive(path):
                    lines.append(f"{path.replace(str(ctx.root) + '/', '', 1)}:{rest}")
        else:
            lines = self._py_grep(rx, base, a.get("glob"), ctx, limit)
        more = len(lines) > limit
        return truncate("\n".join(lines[:limit]) + ("\n... [more results]" if more else "")) \
            or "(no matches)"

    @staticmethod
    def _py_grep(rx, base, glob, ctx, limit):
        import fnmatch
        def walk():
            if base.is_file():
                yield base
                return
            for d, ds, fs in os.walk(base):
                ds[:] = [x for x in ds if x not in IGNORE_DIRS]
                for f in fs:
                    yield Path(d) / f

        files = walk()
        out = []
        for f in files:
            if is_sensitive(f) or (glob and not fnmatch.fnmatch(f.name, glob)):
                continue
            try:
                if f.stat().st_size > 1_000_000 or not _inside(ctx.root, f):
                    continue
                text = _read_text(f)
            except (OSError, ToolError):
                continue
            for i, ln in enumerate(text.splitlines(), 1):
                if rx.search(ln):
                    out.append(f"{f.relative_to(ctx.root)}:{i}:{ln[:300]}")
                    if len(out) > limit:
                        return out
        return out


class Bash(Tool):
    name = "bash"
    kind = "exec"
    description = ("Run a shell command in the project root (inside an isolated container with no "
                   "network by default). Output is truncated; has a timeout.")
    properties = {"command": _prop("string", "Command to run"),
                  "timeout": _prop("integer", "Timeout in seconds")}
    required = ["command"]

    def preview(self, a, ctx):
        self._check(a["command"], ctx)
        return f"$ {a['command']}"

    @staticmethod
    def _check(cmd: str, ctx: Ctx):
        if SENSITIVE_CMD_RE.search(cmd):
            raise ToolError("command references a sensitive file (.env / keys / ~/.ssh): blocked")
        ctx.get_sandbox().check(cmd)

    def run(self, a, ctx):
        self._check(a["command"], ctx)
        timeout = max(1, min(a.get("timeout") or ctx.cfg.bash_timeout, 3600))
        return ctx.get_sandbox().run(a["command"], timeout)


class CodebaseSearch(Tool):
    name = "codebase_search"
    description = ("Semantic + keyword search over the indexed project. Use for questions like "
                   "'where is X handled'; use grep for exact strings.")
    properties = {"query": _prop("string", "What to look for (natural language or identifiers)"),
                  "top_k": _prop("integer", "Number of results (default 6, max 20)"),
                  "path_glob": _prop("string", "Restrict to paths like 'src/**/*.py'")}
    required = ["query"]

    def run(self, a, ctx):
        from .rag import RagError

        if ctx.index is None:
            raise ToolError("codebase index is not available; use grep / glob")
        try:
            out = ctx.index.search(a["query"], a.get("top_k") or 6, a.get("path_glob"))
        except RagError as e:
            raise ToolError(str(e)) from None
        if ctx.indexer is not None and ctx.indexer.busy():
            out = "(索引更新中,結果可能不完整)\n" + out
        return out


class TodoWrite(Tool):
    name = "todo_write"
    kind = "meta"
    description = "Replace the task list. Each item: {content, status: pending|in_progress|done}."
    properties = {"todos": _prop("array", "List of {content, status}")}
    required = ["todos"]

    def run(self, a, ctx):
        items = []
        for t in a["todos"]:
            if not isinstance(t, dict) or not t.get("content"):
                raise ToolError("each todo needs 'content'")
            st = t.get("status", "pending")
            if st not in ("pending", "in_progress", "done"):
                raise ToolError(f"bad status '{st}'")
            items.append({"content": str(t["content"]), "status": st})
        ctx.todos[:] = items
        mark = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}
        return "\n".join(f"{mark[t['status']]} {t['content']}" for t in items) or "(empty)"


def default_tools() -> dict[str, Tool]:
    ts = [ReadFile(), WriteFile(), EditFile(), ListDir(), Glob(), Grep(), Bash(), CodebaseSearch(), TodoWrite()]
    return {t.name: t for t in ts}
