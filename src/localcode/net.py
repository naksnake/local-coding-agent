"""Controlled web access: SSRF-safe fetching, secret filtering, untrusted-content wrapping
and the per-session taint / approval state."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from math import log2
from urllib.parse import unquote

import httpx

from .config import NetworkCfg, home_dir

UNTRUSTED_TAG = "untrusted_web_content"
USER_AGENT = "localcode/0.1"
TEXT_APP_TYPES = {"application/json", "application/xml", "application/xhtml+xml",
                  "application/ld+json", "application/rss+xml", "application/atom+xml"}
# Ranges that `ipaddress` may treat as global but can reach internal hosts.
EXTRA_BLOCKED = [ipaddress.ip_network(n) for n in
                 ("64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32", "168.63.129.16/32")]


class NetError(Exception):
    pass


# ---- text hygiene ------------------------------------------------------------------
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")
_FORGED_TAG = re.compile(rf"<[\s/]*(?:{UNTRUSTED_TAG}|tool_call|tool_response)\b[^>]*>?", re.I)


def clean_ctrl(s: str) -> str:
    """Drop terminal escapes, bidi / zero-width and other control characters (keep \\n, \\t)."""
    return _CTRL.sub("", s)


def visible(s: str) -> str:
    """Escape control / bidi characters so an approval prompt cannot hide part of itself."""
    return "".join(c if c in "\n\t" or c.isprintable() else repr(c)[1:-1] for c in s)


def wrap_untrusted(content: str, source: str) -> str:
    body = clean_ctrl(content)
    while _FORGED_TAG.search(body):  # repeat: removal must not assemble a new tag
        body = _FORGED_TAG.sub("[removed tag]", body)
    body = body.replace("<|", "< |")  # chat-template special tokens
    src = clean_ctrl(source).replace("\n", "").replace('"', "%22").replace("<", "%3C")
    src = src.replace(">", "%3E")[:500]
    return f'<{UNTRUSTED_TAG} source="{src}">\n{body}\n</{UNTRUSTED_TAG}>'


# ---- secret / code detection for outgoing data ---------------------------------------
_SECRETS = [(name, re.compile(p)) for name, p in (
    ("private key", r"-----BEGIN [A-Z ]*PRIVATE KEY"),
    ("SSH public key", r"\bssh-(?:rsa|ed25519) AAAA"),
    ("API key", r"\bsk-[A-Za-z0-9_\-]{16,}"),
    ("GitHub token", r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    ("HF token", r"\bhf_[A-Za-z0-9]{20,}"),
    ("AWS key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("Google key", r"\bAIza[0-9A-Za-z_\-]{30,}"),
    ("Slack token", r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    ("JWT", r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{5,}"),
    ("bearer token", r"(?i)\bbearer\s+[A-Za-z0-9._\-]{20,}"),
    ("credential assignment",
     r"(?i)(?:api[_\-]?key|secret|token|passw(?:or)?d|authorization)[\w]*\s*[:=]\s*[\"']?"
     r"(?=[A-Za-z+/._\-]*\d)[A-Za-z0-9+/._\-]{8,}"),
)]
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)


def find_secret(text: str, env: dict | None = None) -> str | None:
    for name, rx in _SECRETS:
        if rx.search(text):
            return name
    for k, v in (os.environ if env is None else env).items():
        if _SECRET_ENV.search(k) and len(v) >= 8 and v in text:
            return f"value of environment variable {k}"
    return None


def _entropy(s: str) -> float:
    return -sum(p * log2(p) for p in (s.count(c) / len(s) for c in set(s)))


def check_query(q: str) -> None:
    """Refuse search queries that look like they carry secrets or source code."""
    if found := find_secret(q):
        raise NetError(f"query blocked: looks like it contains a secret ({found})")
    for tok in re.findall(r"[A-Za-z0-9+/=_\-]{32,}", q):
        if _entropy(tok) > 4.2 and any(c.isdigit() for c in tok):
            raise NetError("query blocked: contains a high-entropy token (possible secret)")
    if len(q) > 400 or q.count("\n") >= 3:
        raise NetError("query blocked: too long / looks like a code block; search with keywords")


# ---- SSRF protection -------------------------------------------------------------------
def blocked_ip(addr: str) -> bool:
    if "%" in addr:
        return True
    ip = ipaddress.ip_address(addr)
    if ip.version == 6 and (ip.ipv4_mapped is not None or ip.is_site_local):
        return True
    if (not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_multicast or ip.is_reserved or ip.is_unspecified):
        return True
    return any(ip.version == n.version and ip in n for n in EXTRA_BLOCKED)


def parse_url(url: str) -> httpx.URL:
    if not isinstance(url, str) or not url or len(url) > 2048 or "\\" in url \
            or any(c.isspace() or ord(c) < 32 for c in url):
        raise NetError("invalid URL")
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://[^/?#]*@", url):
        raise NetError("URLs with user:password are not allowed")
    try:
        u = httpx.URL(url)
        host, port = u.host, u.port
    except (httpx.InvalidURL, ValueError, UnicodeError):
        raise NetError("invalid URL") from None
    if u.scheme not in ("http", "https"):
        raise NetError("only http/https URLs are allowed")
    if u.userinfo or not host or "%" in host:
        raise NetError("invalid URL host")
    if port not in (None, 80, 443):
        raise NetError(f"port {port} is not allowed (80/443 only)")
    return u


def url_key(url: str) -> str:
    try:
        return str(httpx.URL(url).copy_with(fragment=None))
    except (httpx.InvalidURL, ValueError, UnicodeError, TypeError):
        return url


def resolve_checked(host: str, port: int, resolver=socket.getaddrinfo) -> str:
    """Resolve once, reject if ANY address is internal, return the address to connect to."""
    try:
        infos = resolver(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise NetError(f"cannot resolve {host}: {e}") from None
    ips = list(dict.fromkeys(i[4][0] for i in infos))
    if not ips:
        raise NetError(f"cannot resolve {host}")
    for ip in ips:
        if blocked_ip(ip):
            raise NetError(f"blocked: {host} resolves to a private/loopback/reserved address")
    return ips[0]


def log_access(host: str, status: int | str) -> None:
    """Only domain and status code are logged, never paths or queries."""
    try:
        home_dir().mkdir(parents=True, exist_ok=True)
        with (home_dir() / "net.log").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {host} {status}\n")
    except OSError:
        pass


def _read_limited(resp: httpx.Response, limit: int, deadline: float) -> bytes:
    enc = resp.headers.get("content-encoding", "identity").strip().lower()
    if enc not in ("", "identity", "gzip", "x-gzip", "deflate"):
        raise NetError(f"unsupported content-encoding: {enc[:20]}")
    decomp = zlib.decompressobj(47) if enc in ("gzip", "x-gzip", "deflate") else None
    buf = bytearray()
    try:
        for chunk in resp.iter_raw():
            if decomp:
                chunk = decomp.decompress(chunk, limit + 1 - len(buf))
            buf += chunk
            if len(buf) > limit or (decomp and decomp.unconsumed_tail):
                raise NetError(f"response larger than {limit} bytes")
            if time.monotonic() > deadline:
                raise NetError("request timed out")
    except zlib.error:
        raise NetError("corrupt compressed response") from None
    return bytes(buf)


def safe_get(url: str, cfg: NetworkCfg, gate: Callable[[str, str, int], None],
             resolver=socket.getaddrinfo, transport=None) -> tuple[str, str, str]:
    """GET with SSRF checks on every hop. Returns (final_url, content_type, text).

    The connection goes to the already-verified IP (Host header + SNI keep the name), so a
    second DNS answer cannot redirect it (rebinding).
    """
    deadline = time.monotonic() + cfg.timeout
    for hop in range(cfg.max_redirects + 1):
        u = parse_url(url)
        host = u.raw_host.decode("ascii")
        # punycode host: an approval prompt must not be spoofable by look-alike characters
        gate(host, str(u), hop)  # policy / user approval, before any network traffic
        ip = resolve_checked(host, u.port or (443 if u.scheme == "https" else 80), resolver)
        try:
            with httpx.Client(transport=transport, trust_env=False, follow_redirects=False,
                              timeout=cfg.timeout) as client:
                req = client.build_request(
                    "GET", u.copy_with(host=ip, fragment=None), extensions={"sni_hostname": host},
                    headers={"Host": u.netloc.decode("ascii"), "User-Agent": USER_AGENT,
                             "Accept": "text/html,text/*;q=0.9,application/json;q=0.8",
                             "Accept-Encoding": "identity"})
                resp = client.send(req, stream=True)
                try:
                    log_access(host, resp.status_code)
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            raise NetError("redirect without a location")
                        try:
                            url = str(u.join(loc))
                        except (httpx.InvalidURL, ValueError, UnicodeError):
                            raise NetError("invalid redirect location") from None
                        continue
                    if resp.status_code != 200:
                        raise NetError(f"HTTP {resp.status_code} from {host}")
                    ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    if not (ctype.startswith("text/") or ctype in TEXT_APP_TYPES):
                        raise NetError(f"non-text content-type refused: {ctype[:60] or '(none)'}")
                    size = resp.headers.get("content-length", "")
                    if size.isdigit() and int(size) > cfg.max_bytes:
                        raise NetError(f"response larger than {cfg.max_bytes} bytes")
                    data = _read_limited(resp, cfg.max_bytes, deadline)
                    try:
                        text = data.decode(resp.charset_encoding or "utf-8", errors="replace")
                    except LookupError:
                        text = data.decode("utf-8", errors="replace")
                    return str(u), ctype, text
                finally:
                    resp.close()
        except httpx.HTTPError as e:
            log_access(host, "error")
            raise NetError(f"request to {host} failed: {type(e).__name__}") from None
    raise NetError(f"too many redirects (>{cfg.max_redirects})")


# ---- session state: mode, approvals, taint ---------------------------------------------
_URL_RE = re.compile(r"""https?://[^\s<>"'`()\[\]{}\x7f-\U0010ffff]+""")


def extract_urls(text: str) -> set[str]:
    return {url_key(m.rstrip(".,;:!?")) for m in _URL_RE.findall(text)}


def domain_matches(host: str, patterns: list[str]) -> bool:
    host = host.lower().rstrip(".")
    for p in (x.lower().rstrip(".") for x in patterns):
        if host == p or (p.startswith("*.") and host.endswith(p[1:])):
            return True
    return False


@dataclass
class NetState:
    cfg: NetworkCfg
    mode: str = "ask"
    confirm: Callable[[str, str], str] | None = None
    resolver: Callable = socket.getaddrinfo
    transport: httpx.BaseTransport | None = None
    tainted: bool = False  # web content is in the context (until /clear)
    approved_domains: set = field(default_factory=set)
    approved_urls: set = field(default_factory=set)
    web_urls: set = field(default_factory=set)  # URLs that appeared in web content
    user_urls: set = field(default_factory=set)  # URLs typed by the user

    def reset(self) -> None:
        self.tainted = False
        for s in (self.approved_domains, self.approved_urls, self.web_urls, self.user_urls):
            s.clear()

    def note_user_text(self, text: str) -> None:
        self.user_urls |= extract_urls(text)

    def add_web_content(self, text: str) -> None:
        self.tainted = True
        self.web_urls |= extract_urls(text)

    def ask(self, title: str, detail: str) -> None:
        if self.confirm is None:
            raise NetError("denied: this web access needs interactive confirmation "
                           "(non-interactive mode)")
        ans = (self.confirm(title, detail) or "n").strip().lower()
        if ans not in ("y", "yes", "a", "always"):
            raise NetError("denied by user")

    def check_domain(self, host: str, detail: str) -> None:
        if self.mode == "off":
            raise NetError("network access is off (/net)")
        if domain_matches(host, self.cfg.allowed_domains):
            return
        if self.mode == "allowlist":
            raise NetError(f"domain not in allowlist: {host}")
        if host not in self.approved_domains:
            self.ask("web 存取新網域", f"網域:{host}\n{detail}")
            self.approved_domains.add(host)

    def gate(self, host: str, url: str, hop: int) -> None:
        """Approval policy for web_fetch; called before every hop."""
        key = url_key(url)
        if hop == 0 and (self.tainted or key in self.web_urls) \
                and key not in self.user_urls and key not in self.approved_urls:
            if self.mode != "ask" and not domain_matches(host, self.cfg.allowed_domains):
                self.check_domain(host, url)  # off / not allowlisted: refuse without asking
            why = "此 URL 出自網頁內容" if key in self.web_urls else "context 含網頁內容,URL 可能受其影響"
            self.ask("web_fetch 再次確認", f"URL:{unquote(url) if len(url) < 500 else url}\n"
                                        f"實際請求:{url}\n原因:{why}")
            self.approved_urls.add(key)
            self.approved_domains.add(host)
            return
        self.check_domain(host, f"URL:{url}")
