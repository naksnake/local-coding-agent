"""JSONL session storage (system prompt is not stored; it is rebuilt on resume)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .config import home_dir


def sessions_dir() -> Path:
    d = home_dir() / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    for private in (home_dir(), d):  # transcripts contain project content
        private.chmod(0o700)
    return d


class Session:
    def __init__(self, path: Path, root: Path):
        self.path, self.root = path, root

    @classmethod
    def new(cls, root: Path) -> Session:
        sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        return cls(sessions_dir() / f"{sid}.jsonl", root)  # file appears with the first message

    @classmethod
    def open(cls, sid: str, root: Path) -> Session | None:
        p = sessions_dir() / f"{sid}.jsonl"
        return cls(p, root) if p.is_file() and "/" not in sid else None

    @classmethod
    def latest(cls, root: Path) -> Session | None:
        files = sorted(sessions_dir().glob("*.jsonl"), key=lambda p: p.stat().st_mtime,
                       reverse=True)
        for p in files:
            try:
                meta = json.loads(p.open().readline()).get("_meta", {})
            except (OSError, json.JSONDecodeError):
                continue
            if meta.get("root") == str(root):
                return cls(p, root)
        return None

    @classmethod
    def list(cls, root: Path, limit: int = 50) -> list[dict]:
        """Sessions of this project, newest first: {id, title, mtime}."""
        out = []
        files = sorted(sessions_dir().glob("*.jsonl"), key=lambda p: p.stat().st_mtime,
                       reverse=True)
        for p in files:
            title = ""
            try:
                with p.open(encoding="utf-8") as f:
                    if json.loads(f.readline()).get("_meta", {}).get("root") != str(root):
                        continue
                    for ln in f:
                        m = json.loads(ln)
                        if m.get("role") == "user":
                            title = str(m.get("content") or "").strip()[:80]
                            break
            except (OSError, ValueError, AttributeError):
                if not title:
                    continue
            out.append({"id": p.stem, "title": title or p.stem, "mtime": p.stat().st_mtime})
            if len(out) >= limit:
                break
        return out

    @property
    def id(self) -> str:
        return self.path.stem

    def append(self, msgs: list[dict]) -> None:
        if not self.path.exists():
            meta = {"_meta": {"id": self.id, "root": str(self.root)}}
            self.path.write_text(json.dumps(meta) + "\n", encoding="utf-8")
        with self.path.open("a+", encoding="utf-8") as f:
            f.seek(0, 2)
            if f.tell() > 0:  # a crash may leave a torn last line: start on a fresh line
                f.seek(f.tell() - 1)
                if f.read(1) != "\n":
                    f.write("\n")
            for m in msgs:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def load(self) -> list[dict]:
        out = []
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(ln)
            except json.JSONDecodeError:
                continue  # tolerate a torn last line
            if "_compact" in d:
                out = []  # history before a /compact is superseded by the summary after it
            elif "_meta" not in d:
                out.append(d)
        return out
