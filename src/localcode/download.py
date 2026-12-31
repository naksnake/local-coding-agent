"""Safe model downloads: host allowlist (re-checked on every redirect), format policy,
Range resume, `.partial` files and SHA256 verification before the final rename.
This module is never exposed to the LLM as a tool."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, urljoin, urlparse

import httpx

MAX_REDIRECTS = 5
HF_EXACT = {"huggingface.co", "hf.co"}
HF_SUFFIX = (".huggingface.co", ".hf.co")
DISK_MARGIN = 0.5 * 1024**3
SAFE_WEIGHTS = (".safetensors",)
UNSAFE_WEIGHTS = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".npz")
AUX_EXT = (".json", ".txt", ".model", ".jinja")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+\-]*$")


class DownloadError(Exception):
    pass


class ChecksumError(DownloadError):
    pass


def safe_relpath(name: str) -> str:
    """Validate a remote file name (optionally in sub-dirs): no traversal, no odd characters."""
    if not isinstance(name, str) or not name or len(name) > 255 or "\\" in name or "\x00" in name:
        raise DownloadError(f"unsafe file name: {name!r}")
    parts = name.split("/")
    if name.startswith("/") or any(p in ("", ".", "..") or not _NAME_RE.match(p) for p in parts):
        raise DownloadError(f"unsafe file name: {name!r}")
    return name


def dest_in(base: Path, name: str) -> Path:
    base_r = Path(os.path.realpath(base))
    p = Path(os.path.realpath(base_r / safe_relpath(name)))
    if not p.is_relative_to(base_r):
        raise DownloadError(f"file name escapes target directory: {name!r}")
    return p


def check_format(name: str, backend: str, allow_unsafe: bool = False) -> str | None:
    """Return None if `name` may be downloaded for `backend`, else the reason it is refused.
    A returned string starting with 'warn:' means allowed-with-warning (unsafe flag used)."""
    low = name.lower()
    if low.endswith(".py"):
        return "python files are never downloaded (no remote code)"
    if backend == "llama.cpp":
        return None if low.endswith(".gguf") else "llama.cpp only accepts .gguf files"
    if low.endswith(SAFE_WEIGHTS) or low.endswith(AUX_EXT):
        return None
    if low.endswith(UNSAFE_WEIGHTS):
        if allow_unsafe:
            return "warn: unsafe pickle-based weight format"
        return "unsafe weight format (use safetensors, or pass --allow-unsafe-format)"
    return "unsupported file type"


class Policy:
    def __init__(self, endpoint: str, extra_hosts: list[str] | None = None):
        self.endpoint = endpoint.rstrip("/")
        ep = urlparse(self.endpoint)
        self.ep_host, self.ep_port = (ep.hostname or "").lower(), ep.port
        self.extra = {h.lower() for h in (extra_hosts or [])}

    def host_ok(self, host: str) -> bool:
        if host == self.ep_host or host in self.extra or host in HF_EXACT:
            return True
        return host.endswith(HF_SUFFIX)

    def is_primary(self, host: str) -> bool:
        return host == self.ep_host or host in HF_EXACT

    def check_url(self, url: str) -> str:
        u = urlparse(url)
        host = (u.hostname or "").lower()
        if u.username or u.password or "@" in u.netloc:
            raise DownloadError("URL with credentials refused")
        if not host or not self.host_ok(host):
            raise DownloadError(f"host not allowed: {host or url!r}")
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and host != self.ep_host:
            raise DownloadError("IP-literal hosts are not allowed")
        loopback_ep = host == self.ep_host and (ip is not None and ip.is_loopback
                                                or host == "localhost")
        if u.scheme != "https" and not (u.scheme == "http" and loopback_ep):
            raise DownloadError(f"scheme not allowed: {u.scheme!r} (https required)")
        allowed_port = {None, 443} | ({self.ep_port} if host == self.ep_host else set())
        if u.port not in allowed_port:
            raise DownloadError(f"port not allowed: {u.port}")
        return host


def hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def resolve_url(policy: Policy, repo: str, filename: str, revision: str = "main") -> str:
    return f"{policy.endpoint}/{repo}/resolve/{revision}/{quote(filename)}"


def _sha_from_etag(v: str | None) -> str | None:
    v = (v or "").strip().strip('"')
    return v.lower() if re.fullmatch(r"[0-9a-fA-F]{64}", v) else None


class Downloader:
    def __init__(self, policy: Policy, transport: httpx.BaseTransport | None = None,
                 token: str | None = None, on_progress: Callable[[str, int, int], None] | None = None):
        self.policy, self.token, self.on_progress = policy, token, on_progress
        self.client = httpx.Client(transport=transport, follow_redirects=False,
                                   timeout=httpx.Timeout(60.0, connect=15.0))

    def close(self) -> None:
        self.client.close()

    def open(self, method: str, url: str, headers: dict | None = None):
        """Send a request, following redirects manually and re-validating every hop."""
        # identity: a compressed body would not match Content-Length, Range or the hash
        headers = {"Accept-Encoding": "identity"} | (headers or {})
        meta: dict[str, str] = {}
        for _ in range(MAX_REDIRECTS + 1):
            host = self.policy.check_url(url)
            h = dict(headers)
            if self.token and self.policy.is_primary(host):  # token never goes to CDNs
                h["Authorization"] = f"Bearer {self.token}"
            resp = self.client.send(self.client.build_request(method, url, headers=h), stream=True)
            if linked := resp.headers.get("x-linked-etag"):
                meta["etag"] = linked
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                nxt = urljoin(url, resp.headers["location"])
                resp.close()
                url = nxt
                continue
            return resp, meta
        raise DownloadError(f"too many redirects (>{MAX_REDIRECTS})")

    def get_json(self, url: str):
        resp, _ = self.open("GET", url, {"Accept": "application/json"})
        try:
            if resp.status_code != 200:
                raise DownloadError(f"HTTP {resp.status_code} for {url}")
            return resp.json() if resp.read() else None
        finally:
            resp.close()

    def download_file(self, url: str, dest: Path, expected_sha: str | None = None,
                      need_hash: bool = True, attempts: int = 3, label: str = "") -> Path:
        label = label or dest.name
        expected_sha = (expected_sha or "").lower() or None
        if dest.exists():
            if need_hash and not expected_sha:  # ask the hub, so a re-run keeps verified files
                resp, meta = self.open("HEAD", url)
                resp.close()
                expected_sha = _sha_from_etag(meta.get("etag"))
            if expected_sha and _sha256_file(dest) == expected_sha:
                return dest
            if not expected_sha and not need_hash:
                return dest
            dest.unlink()
        dest.parent.mkdir(parents=True, exist_ok=True)
        last: Exception | None = None
        for _ in range(attempts):
            try:
                return self._attempt(url, dest, expected_sha, need_hash, label)
            except httpx.TransportError as e:  # interrupted: keep .partial, resume
                last = e
        raise DownloadError(f"download interrupted ({last}); re-run to resume") from None

    def _attempt(self, url, dest: Path, expected_sha, need_hash, label) -> Path:
        part = dest.with_name(dest.name + ".partial")
        offset = part.stat().st_size if part.exists() else 0
        resp, meta = self.open("GET", url, {"Range": f"bytes={offset}-"} if offset else None)
        try:
            expected_sha = expected_sha or _sha_from_etag(meta.get("etag"))
            total = None
            if resp.status_code == 206:
                m = re.match(r"bytes (\d+)-\d+/(\d+|\*)", resp.headers.get("content-range", ""))
                if not m or int(m.group(1)) != offset:
                    raise DownloadError("server returned an unexpected byte range")
                total = int(m.group(2)) if m.group(2) != "*" else None
            elif resp.status_code == 200:
                offset = 0  # server ignored Range: restart from scratch
                total = int(resp.headers["content-length"]) if "content-length" in resp.headers \
                    else None
            elif resp.status_code == 416:
                m = re.match(r"bytes \*/(\d+)", resp.headers.get("content-range", ""))
                if m and int(m.group(1)) == offset and part.exists():
                    return self._finish(part, dest, expected_sha, need_hash)
                part.unlink(missing_ok=True)
                raise httpx.ReadError("stale partial file discarded")  # retried from scratch
            else:
                raise DownloadError(f"HTTP {resp.status_code} for {url}")
            remaining = (total - offset) if total is not None else 0
            probe = part.parent if part.exists() or part.parent.exists() else dest.parent
            if remaining and shutil.disk_usage(probe).free < remaining + DISK_MARGIN:
                raise DownloadError(f"not enough disk space for {label} "
                                    f"(need {remaining / 1024**3:.1f} GB)")
            h = hashlib.sha256()
            if offset:
                with part.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
            done = offset
            with part.open("ab" if offset else "wb") as f:
                for chunk in resp.iter_bytes():
                    f.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if self.on_progress:
                        self.on_progress(label, done, total or 0)
            if total is not None and done != total:
                raise httpx.ReadError("short read")
            return self._finish(part, dest, expected_sha, need_hash, h.hexdigest())
        finally:
            resp.close()

    @staticmethod
    def _finish(part: Path, dest: Path, expected, need_hash, digest: str | None = None) -> Path:
        if need_hash:
            if not expected:
                raise DownloadError(f"no SHA256 available for {dest.name}; refusing unverified "
                                    "weights (kept as .partial)")
            digest = digest or _sha256_file(part)
            if digest != expected:
                part.unlink(missing_ok=True)
                raise ChecksumError(f"SHA256 mismatch for {dest.name}: expected {expected[:12]}…, "
                                    f"got {digest[:12]}…")
        os.replace(part, dest)
        return dest


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


sha256_file = _sha256_file
