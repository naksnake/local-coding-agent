"""LLM client abstraction + OpenAI-compatible (llama.cpp / vLLM) implementation."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from .config import Config, Endpoint
from .parsing import ToolCall


class LLMError(Exception):
    pass


@dataclass
class ChatResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)


class LLMClient(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             on_token: Callable[[str], None] | None = None) -> ChatResponse: ...

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class _Retry(Exception):
    pass


class OpenAICompatClient(LLMClient):
    def __init__(self, cfg: Config, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg
        self._transport = transport
        self._sleep = sleep

    def _http(self, ep: Endpoint) -> httpx.Client:
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        return httpx.Client(base_url=ep.base_url.rstrip("/"), headers=headers,
                            timeout=httpx.Timeout(ep.timeout, connect=10.0),
                            transport=self._transport, trust_env=False)

    def chat(self, messages, tools=None, on_token=None) -> ChatResponse:
        ep = self.cfg.chat
        payload: dict = {"model": ep.model, "messages": messages, "stream": True,
                         "stream_options": {"include_usage": True},
                         "temperature": self.cfg.temperature}
        if self.cfg.max_tokens:
            payload["max_tokens"] = self.cfg.max_tokens
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.cfg.backend == "llama.cpp":
            payload["cache_prompt"] = True  # llama-server prompt caching
        last: Exception | None = None
        for attempt in range(ep.max_retries + 1):
            emitted = []
            try:
                return self._stream(ep, payload, on_token, emitted)
            except (_Retry, httpx.TransportError) as e:
                last = e
                if emitted or attempt == ep.max_retries:
                    break
                self._sleep(min(2**attempt, 8))
        what = "server error from" if isinstance(last, _Retry) else "cannot reach"
        raise LLMError(f"{what} chat server at {ep.base_url}: {last}")

    def _stream(self, ep, payload, on_token, emitted) -> ChatResponse:
        resp = ChatResponse()
        parts: dict[int, dict] = {}
        with self._http(ep) as c, c.stream("POST", "/chat/completions", json=payload) as r:
            if r.status_code >= 500 or r.status_code == 429:
                raise _Retry(f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:500]}")
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:500]}")
            aborted = getattr(on_token, "aborted", None)  # set by callers that can cancel
            for line in r.iter_lines():
                if aborted and aborted():
                    raise LLMError("aborted")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if ev.get("error"):  # e.g. context overflow reported mid-stream
                    err = ev["error"]
                    msg = err.get("message") if isinstance(err, dict) else err
                    raise LLMError(f"server error: {str(msg)[:500]}")
                if ev.get("usage"):
                    resp.usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        emitted.append(1)
                        resp.content += d["content"]
                        if on_token:
                            on_token(d["content"])
                    for tc in d.get("tool_calls") or []:
                        emitted.append(1)
                        p = parts.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                        p["id"] = tc.get("id") or p["id"]
                        fn = tc.get("function") or {}
                        p["name"] += fn.get("name") or ""
                        args = fn.get("arguments") or ""
                        p["args"] += args if isinstance(args, str) else json.dumps(args)
                    if ch.get("finish_reason"):
                        resp.finish_reason = ch["finish_reason"]
        resp.tool_calls = [ToolCall(p["name"], p["args"], p["id"]) for _, p in sorted(parts.items())]
        return resp

    def embed(self, texts: list[str]) -> list[list[float]]:
        ep = self.cfg.embedding
        try:
            with self._http(ep) as c:
                r = c.post("/embeddings", json={"model": ep.model, "input": texts})
            r.raise_for_status()
            return [d["embedding"] for d in sorted(r.json()["data"], key=lambda x: x["index"])]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            raise LLMError(f"embedding request failed: {e}") from None
