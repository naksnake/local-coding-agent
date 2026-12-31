"""In-process fake Hugging Face (huggingface.co redirect -> CDN) built on httpx.MockTransport."""

import hashlib
import re
from urllib.parse import unquote

import httpx


class Flaky(httpx.SyncByteStream):
    def __init__(self, data: bytes, fail_after: int):
        self.data, self.fail_after = data, fail_after

    def __iter__(self):
        yield self.data[: self.fail_after]
        raise httpx.ReadError("connection dropped")


class FakeHF:
    def __init__(self, repos: dict[str, dict[str, bytes]], flaky: int = 0, corrupt: bool = False,
                 cdn_redirect: str | None = None):
        self.repos, self.flaky, self.corrupt, self.cdn_redirect = repos, flaky, corrupt, cdn_redirect
        self.requests: list[httpx.Request] = []

    def transport(self):
        return httpx.MockTransport(self.handle)

    @staticmethod
    def sha(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def hosts(self):
        return [r.url.host for r in self.requests]

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        host, path = req.url.host, req.url.path
        if host == "huggingface.co":
            m = re.match(r"^/([^/]+/[^/]+)/resolve/main/(.+)$", path)
            if m:
                repo, name = m.group(1), unquote(m.group(2))
                data = self.repos[repo][name]
                return httpx.Response(302, headers={
                    "location": f"https://cdn-lfs.hf.co/{repo}/{name}",
                    "x-linked-etag": f'"{self.sha(data)}"'})
            m = re.match(r"^/api/models/([^/]+/[^/]+)$", path)
            if m:
                sib = [{"rfilename": n, "size": len(d), "lfs": {"sha256": self.sha(d)}}
                       for n, d in self.repos[m.group(1)].items()]
                return httpx.Response(200, json={"siblings": sib})
        if host == "cdn-lfs.hf.co":
            if self.cdn_redirect:
                return httpx.Response(302, headers={"location": self.cdn_redirect})
            m = re.match(r"^/([^/]+/[^/]+)/(.+)$", path)
            data = self.repos[m.group(1)][unquote(m.group(2))]
            if self.corrupt:
                data = b"X" + data[1:]
            rng = re.match(r"bytes=(\d+)-", req.headers.get("range", ""))
            if rng:
                start = int(rng.group(1))
                if start >= len(data):
                    return httpx.Response(416, headers={"content-range": f"bytes */{len(data)}"})
                body = data[start:]
                return httpx.Response(206, content=body, headers={
                    "content-range": f"bytes {start}-{len(data) - 1}/{len(data)}"})
            if self.flaky > 0:
                self.flaky -= 1
                return httpx.Response(200, headers={"content-length": str(len(data))},
                                      stream=Flaky(data, len(data) // 2))
            return httpx.Response(200, content=data)
        return httpx.Response(200, content=b"evil")  # any other host (should never be reached)
