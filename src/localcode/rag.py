"""Local code index in .localcode/index.db: gitignore-aware chunking, FTS5 (BM25) + vector
search fused with RRF, incremental and resumable. File content is re-read from disk for results."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .catalog import load_catalog
from .config import Config, home_dir, is_local_endpoint
from .llm import LLMClient, LLMError
from .paths import IGNORE_DIRS, PathError, resolve_in_root

MAX_FILE = 1_000_000
MAX_CHUNK_CHARS = 4000  # keeps one chunk within a small embedding context
BATCH = 16
MAX_RESULT_CHARS = 12_000
CANDIDATES = 30
RRF_K = 60
PROBE = "localcode embedding model probe"
LOCKFILES = {"package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "go.sum",
             "bun.lockb", "Cargo.lock", "Gemfile.lock", "composer.lock", "poetry.lock",
             "Pipfile.lock", "uv.lock", "flake.lock"}
SKIP_SUFFIXES = (".min.js", ".min.css", ".map", ".lock", ".svg")
DOC_SUFFIXES = (".md", ".markdown", ".rst", ".txt", ".adoc")


class RagError(Exception):
    pass


@dataclass
class Stats:
    indexed: int = 0
    skipped: int = 0
    removed: int = 0
    embedded: int = 0
    reused: int = 0
    stopped: bool = False

    def __str__(self):
        s = (f"更新 {self.indexed} 檔、未變動 {self.skipped}、移除 {self.removed};"
             f"嵌入 {self.embedded} 段、沿用 {self.reused} 段")
        return s + ("(已中斷,再執行一次即可續傳)" if self.stopped else "")


# ---- which files --------------------------------------------------------------------
def list_files(root: Path) -> list[str]:
    """Project files with .gitignore honoured (ripgrep, else git). Never guesses: without
    either tool we refuse, because ignored files often hold secrets."""
    if shutil.which("rg"):
        cmd, ok = ["rg", "--no-config", "--files", "--null", "--no-require-git"], (0, 1)
    elif shutil.which("git"):
        # core.fsmonitor in a repo's config could execute code: force it off
        cmd = ["git", "-c", "core.fsmonitor=false", "ls-files", "-co", "--exclude-standard", "-z"]
        ok = (0,)
    else:
        raise RagError("建立索引需要 ripgrep 或 git(才能遵守 .gitignore)")
    try:
        r = subprocess.run(cmd, cwd=root, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise RagError("列出檔案逾時") from None
    if r.returncode not in ok:
        raise RagError(f"無法列出檔案:{r.stderr.decode(errors='replace')[:200]}")
    names = (raw.decode("utf-8", errors="ignore") for raw in r.stdout.split(b"\0")
             if raw and raw.decode("utf-8", errors="ignore").encode() == raw)
    return sorted(names)  # names that are not UTF-8 cannot be stored: skipped


def readable(root: Path, rel: str) -> str | None:
    """Text of `rel` if it may be indexed, else None (sensitive, outside, big, binary...)."""
    parts = Path(rel).parts
    name = parts[-1] if parts else ""
    if (not name or IGNORE_DIRS & set(parts) or name in LOCKFILES
            or name.lower().endswith(SKIP_SUFFIXES)):
        return None
    try:
        p = resolve_in_root(root, rel)
        if (root / rel).is_symlink() or not p.is_file() or p.stat().st_size > MAX_FILE:
            return None
        data = p.read_bytes()
    except (PathError, OSError, UnicodeError):
        return None
    if b"\x00" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


# ---- chunking ------------------------------------------------------------------------
def _windows(lines: list[str], start: int, end: int, size: int, overlap: int):
    i = start
    while i < end:
        j, chars = i, 0
        while j < end and j - i < size and (j == i or chars + len(lines[j]) < MAX_CHUNK_CHARS):
            chars += len(lines[j]) + 1
            j += 1
        yield i, j
        if j >= end:
            return
        i = max(j - min(overlap, (j - i) // 4), i + 1)


def _sections(lines: list[str]) -> list[int]:
    """Line numbers where a document heading starts (markdown '#' / rst underline)."""
    starts, fenced = [0], False
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(r"#{1,6}\s", ln):
            starts.append(i)
        elif not fenced and i and re.fullmatch(r"(=+|-{3,}|~+)\s*", ln) and lines[i - 1].strip():
            starts.append(i - 1)
    out = [0]
    for s in sorted(set(starts)):
        if s - out[-1] >= 5:  # merge tiny sections into the previous one
            out.append(s)
    return out


def chunk(rel: str, text: str, size: int = 60, overlap: int = 10) -> list[tuple[int, int, str]]:
    """[(first_line, last_line, body)] with 1-based inclusive line numbers."""
    lines = text.splitlines()
    if rel.lower().endswith(DOC_SUFFIXES):
        heads = _sections(lines)
        spans = list(zip(heads, [*heads[1:], len(lines)], strict=True))
    else:
        spans = [(0, len(lines))]
    out = []
    for a, b in spans:
        for i, j in _windows(lines, a, b, size, overlap):
            body = "\n".join(lines[i:j])[:MAX_CHUNK_CHARS]
            if body.strip():
                out.append((i + 1, j, body))
    return out


def terms(text: str) -> str:
    """Index / query text with camelCase and snake_case identifiers split into words."""
    out = []
    for word in re.findall(r"\w+", text):
        out.append(word.lower())
        parts = [p for piece in word.split("_") for p in
                 re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[A-Z]+|\d+", piece)]
        if len(parts) > 1:
            out.extend(p.lower() for p in parts)
            out.append("".join(parts).lower())
    return " ".join(out)


def _vec(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(a))
    return a / n if n else a


# ---- index ---------------------------------------------------------------------------
class Index:
    def __init__(self, root: Path, cfg: Config, client: LLMClient, use_vec: bool = True):
        self.root, self.cfg, self.client = Path(os.path.realpath(root)), cfg, client
        self.path = self.root / ".localcode" / "index.db"
        self.lock = threading.Lock()  # one writer at a time
        self.use_vec = use_vec

    def exists(self) -> bool:
        return self.path.is_file()

    def _check_location(self) -> None:
        d = self.path.parent
        if d.is_symlink() or self.path.is_symlink():
            raise RagError(".localcode 或 index.db 是符號連結,拒絕使用")

    def _check_endpoint(self) -> None:
        url = self.cfg.embedding.base_url
        if not is_local_endpoint(url, self.cfg.allowed_hosts):
            raise RagError(f"embedding 端點 {url} 非本機且未列入 allowed_hosts,拒絕送出程式碼")

    def _connect(self) -> tuple[sqlite3.Connection, bool]:
        self._check_location()
        self.path.parent.mkdir(exist_ok=True)
        ignore = self.path.parent / ".gitignore"
        if not ignore.exists():
            ignore.write_text("index.db*\n")
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA trusted_schema=OFF")  # an index.db shipped by a repo stays inert
        vec = False
        if self.use_vec:
            try:
                import sqlite_vec

                db.enable_load_extension(True)
                sqlite_vec.load(db)
                db.enable_load_extension(False)
                vec = True
            except (ImportError, AttributeError, sqlite3.Error):
                vec = False
        try:
            self._schema(db)
        except sqlite3.Error as e:
            db.close()
            raise RagError(f"索引檔損壞:{e};請用 localcode index --rebuild 重建") from None
        return db, vec

    @staticmethod
    def _schema(db) -> None:
        db.executescript(
            "PRAGMA journal_mode=WAL;"
            "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);"
            "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, hash TEXT, mtime INT, size INT);"
            "CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT, start INT,"
            " stop INT, hash TEXT, vec BLOB);"
            "CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);"
            "CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(terms);")

    def _prefixes(self) -> tuple[str, str]:
        """(query, document) prefixes: config, else the catalog entry of the active model."""
        try:
            active = json.loads((home_dir() / "state.json").read_text()).get("embedding")
        except (OSError, ValueError):
            active = None
        e = load_catalog().get(active) if active else None
        rag = self.cfg.rag
        return (rag.query_prefix or (e.query_prefix if e else ""),
                rag.document_prefix or (e.document_prefix if e else ""))

    def _embed(self, texts: list[str]) -> list[np.ndarray]:
        out = self.client.embed(texts)
        if len(out) != len(texts) or not all(out):
            raise LLMError("embedding server returned an unexpected number of vectors")
        return [_vec(v) for v in out]

    def _model_changed(self, db, probe: np.ndarray, doc_prefix: str) -> bool:
        row = db.execute("SELECT value FROM meta WHERE key='probe'").fetchone()
        if not row:
            return False
        old = np.asarray(json.loads(row[0]), dtype=np.float32)
        pre = db.execute("SELECT value FROM meta WHERE key='prefix'").fetchone()
        return (old.shape != probe.shape or float(old @ probe) < 0.99
                or (pre is not None and pre[0] != doc_prefix))

    def clear(self) -> None:
        self._check_location()
        for suffix in ("", "-wal", "-shm"):
            self.path.with_name(self.path.name + suffix).unlink(missing_ok=True)

    # ---- update --------------------------------------------------------------------
    def update(self, paths: list[str] | None = None, rebuild: bool = False,
               say: Callable[[str], None] | None = None,
               stop: threading.Event | None = None) -> Stats:
        """Bring the index up to date (all files, or just `paths`). Commits file by file."""
        self._check_endpoint()
        with self.lock:
            if rebuild:
                self.clear()
                paths = None
            listing = list_files(self.root)
            db, _ = self._connect()
            try:
                return self._update(db, listing, paths, say, stop)
            except LLMError as e:
                raise RagError(f"embedding 失敗(已完成的檔案保留,可續傳):{e}") from None
            except sqlite3.Error as e:
                raise RagError(f"索引資料庫錯誤:{e}(可用 --rebuild 重建)") from None
            finally:
                db.close()

    def _update(self, db, listing, paths, say, stop) -> Stats:
        st = Stats()
        query_prefix, doc_prefix = self._prefixes()
        probe = self._embed([PROBE])[0]
        if self._model_changed(db, probe, doc_prefix):
            raise RagError("embedding 模型已變更,索引需重建:/index rebuild 或 localcode index --rebuild")
        with db:
            db.execute("INSERT OR IGNORE INTO meta VALUES('probe', ?)",
                       (json.dumps(probe.tolist()),))
            db.execute("INSERT OR IGNORE INTO meta VALUES('prefix', ?)", (doc_prefix,))
        known = {r[0]: r[1:] for r in db.execute("SELECT path, hash, mtime, size FROM files")}
        current = set(listing)
        if paths is None:
            todo, gone = listing, set(known) - current
        else:
            todo = [p for p in paths if p in current]
            gone = {p for p in paths if p not in current and p in known}
        for n, rel in enumerate(todo, 1):
            if stop is not None and stop.is_set():
                st.stopped = True
                return st
            try:
                info = (self.root / rel).stat()
            except OSError:
                gone.add(rel)
                continue
            old = known.get(rel)
            if old and paths is None and (old[1], old[2]) == (info.st_mtime_ns, info.st_size):
                st.skipped += 1
                continue
            text = readable(self.root, rel)
            if text is None:
                if old:
                    gone.add(rel)
                continue
            digest = hashlib.sha256(text.encode()).hexdigest()
            if old and old[0] == digest:
                with db:
                    db.execute("UPDATE files SET mtime=?, size=? WHERE path=?",
                               (info.st_mtime_ns, info.st_size, rel))
                st.skipped += 1
                continue
            self._index_file(db, rel, text, digest, info, doc_prefix, st)
            st.indexed += 1
            if say:
                say(f"[{n}/{len(todo)}] {rel}")
        for rel in gone:
            with db:
                self._delete(db, rel)
                db.execute("DELETE FROM files WHERE path=?", (rel,))
            st.removed += 1
        return st

    @staticmethod
    def _delete(db, rel: str) -> None:
        db.execute("DELETE FROM fts WHERE rowid IN (SELECT id FROM chunks WHERE path=?)", (rel,))
        db.execute("DELETE FROM chunks WHERE path=?", (rel,))

    def _index_file(self, db, rel, text, digest, info, doc_prefix, st: Stats) -> None:
        parts = chunk(rel, text, self.cfg.rag.chunk_lines, self.cfg.rag.overlap)
        inputs = [f"{doc_prefix}{rel}\n{body}" for _, _, body in parts]
        hashes = [hashlib.sha256(x.encode()).hexdigest() for x in inputs]
        have = dict(db.execute("SELECT hash, vec FROM chunks WHERE path=?", (rel,)))
        missing = [i for i, h in enumerate(hashes) if h not in have]
        for k in range(0, len(missing), BATCH):
            group = missing[k:k + BATCH]
            for i, v in zip(group, self._embed([inputs[i] for i in group]), strict=True):
                have[hashes[i]] = v.tobytes()
        st.embedded += len(missing)
        st.reused += len(parts) - len(missing)
        with db:  # one transaction per file: an interrupted run never leaves half a file
            self._delete(db, rel)
            for (a, b, body), h in zip(parts, hashes, strict=True):
                cur = db.execute("INSERT INTO chunks(path,start,stop,hash,vec) VALUES(?,?,?,?,?)",
                                 (rel, a, b, h, have[h]))
                db.execute("INSERT INTO fts(rowid, terms) VALUES(?, ?)",
                           (cur.lastrowid, terms(f"{rel}\n{body}")))
            db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)",
                       (rel, digest, info.st_mtime_ns, info.st_size))

    def status(self) -> str:
        if not self.exists():
            return "索引尚未建立(/index 或 localcode index)"
        db, vec = self._connect()
        try:
            files = db.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        finally:
            db.close()
        return f"索引:{files} 檔、{chunks} 段({'sqlite-vec' if vec else 'numpy'})"

    # ---- search ----------------------------------------------------------------------
    def search(self, query: str, top_k: int = 6, path_glob: str | None = None) -> str:
        if not self.exists():
            raise RagError("索引尚未建立:請使用者執行 /index 或 `localcode index`;目前請改用 grep / glob")
        self._check_endpoint()
        top_k = max(1, min(top_k, 20))
        pattern = (path_glob or "*").replace("**/", "*")
        note = ""
        db, vec = self._connect()
        try:
            ranks: list[list[int]] = [self._bm25(db, query, pattern)]
            try:
                query_prefix, doc_prefix = self._prefixes()
                probe, q = self._embed([PROBE, query_prefix + query])
                if self._model_changed(db, probe, doc_prefix):
                    note = "⚠ embedding 模型已變更,索引需重建(/index rebuild);本次只用關鍵字搜尋。\n"
                else:
                    ranks.append(self._nearest(db, vec, q, pattern))
            except LLMError as e:
                note = f"⚠ embedding 服務無法使用,本次只用關鍵字搜尋({str(e)[:80]})。\n"
            score: dict[int, float] = {}
            for ids in ranks:
                for rank, cid in enumerate(ids, 1):
                    score[cid] = score.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            hits = []
            for cid in sorted(score, key=lambda c: (-score[c], c)):
                row = db.execute("SELECT path,start,stop FROM chunks WHERE id=?", (cid,)).fetchone()
                if row and not any(h[0] == row[0] and row[1] <= h[2] and h[1] <= row[2]
                                   for h in hits):
                    hits.append(row)
                if len(hits) >= top_k:
                    break
        except sqlite3.Error as e:
            raise RagError(f"索引資料庫錯誤:{e}(可用 --rebuild 重建)") from None
        finally:
            db.close()
        return note + self._render(hits)

    @staticmethod
    def _bm25(db, query: str, pattern: str) -> list[int]:
        words = list(dict.fromkeys(terms(query).split()))[:32]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)
        return [r[0] for r in db.execute(
            "SELECT c.id FROM fts JOIN chunks c ON c.id = fts.rowid WHERE fts MATCH ? "
            "AND c.path GLOB ? ORDER BY bm25(fts) LIMIT ?", (match, pattern, CANDIDATES))]

    @staticmethod
    def _nearest(db, use_vec: bool, q: np.ndarray, pattern: str) -> list[int]:
        if use_vec:
            return [r[0] for r in db.execute(
                "SELECT id FROM chunks WHERE path GLOB ? AND length(vec)=? "
                "ORDER BY vec_distance_cosine(vec, ?) LIMIT ?",
                (pattern, q.nbytes, q.tobytes(), CANDIDATES))]
        rows = db.execute("SELECT id, vec FROM chunks WHERE path GLOB ? AND length(vec)=?",
                          (pattern, q.nbytes)).fetchall()
        if not rows:
            return []
        sims = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), -1) @ q
        return [rows[i][0] for i in np.argsort(-sims, kind="stable")[:CANDIDATES]]

    def _render(self, hits) -> str:
        out, used = [], 0
        for n, (rel, a, b) in enumerate(hits, 1):
            text = readable(self.root, rel)  # never trust stored content or paths
            if text is None:
                continue
            lines = text.splitlines()[a - 1:b]
            block = f"[{n}] {rel}:{a}-{a + len(lines) - 1}\n" + "\n".join(
                f"{i}\t{ln}" for i, ln in enumerate(lines, a))
            if used + len(block) > MAX_RESULT_CHARS:
                block = block[:MAX_RESULT_CHARS - used] + "\n... [truncated]"
            out.append(block)
            used += len(block)
            if used >= MAX_RESULT_CHARS:
                break
        return "\n\n".join(out) or "(no matches)"


# ---- background updates -----------------------------------------------------------------
class BackgroundIndexer:
    """Runs index updates on one daemon thread; `None` in the queue means "everything"."""

    def __init__(self, index: Index):
        self.index = index
        self.jobs: queue.Queue = queue.Queue()
        self.stopping = threading.Event()
        self.message = ""
        self.pending = 0
        self._count = threading.Lock()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, paths: list[str] | None = None, rebuild: bool = False) -> None:
        with self._count:
            self.pending += 1
        self.jobs.put((paths, rebuild))

    def notify_write(self, path: Path) -> None:
        """Ctx.on_write hook: refresh one file, only if the user already built an index."""
        if not self.index.cfg.rag.auto_update or not self.index.exists():
            return
        try:
            self.submit([path.relative_to(self.index.root).as_posix()])
        except ValueError:
            pass

    def _loop(self) -> None:
        while True:
            paths, rebuild = self.jobs.get()
            try:
                if not self.stopping.is_set():
                    st = self.index.update(paths, rebuild, stop=self.stopping)
                    self.message = str(st)
            except Exception as e:  # the thread must survive, or wait() would hang
                self.message = f"索引失敗:{e}"
            finally:
                with self._count:
                    self.pending -= 1
                self.jobs.task_done()

    def busy(self) -> bool:
        return self.pending > 0

    def wait(self, timeout: float = 60) -> bool:
        """Wait for queued work; False if it is still running after `timeout` seconds."""
        end = time.monotonic() + timeout
        while self.busy() and time.monotonic() < end:
            time.sleep(0.02)
        return not self.busy()

    def stop(self) -> None:
        """Ask the current run to stop after the file in progress (it resumes next time)."""
        self.stopping.set()

