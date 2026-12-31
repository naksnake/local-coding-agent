"""Agent loop: LLM <-> tools with loop detection, retry on bad calls, parallel reads."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .config import Config
from .llm import LLMClient, LLMError
from .net import UNTRUSTED_TAG, wrap_untrusted
from .parsing import ArgError, ToolCall, extract_text_tool_calls, parse_args, validate_args
from .permissions import Permissions
from .prompts import build_system_prompt
from .session import Session
from .tools import Ctx, Tool, ToolError, truncate
from .webtools import web_tools

MAX_BAD_CALLS = 3
LOOP_N = 3


class Ui:
    """No-op UI; the REPL / CLI subclass it."""

    def token(self, s: str) -> None: ...
    def info(self, s: str) -> None: ...
    def warn(self, s: str) -> None: ...
    def tool_start(self, name: str, args: dict) -> None: ...
    def tool_result(self, name: str, text: str) -> None: ...


@dataclass
class TurnResult:
    status: str  # ok | max_steps | loop | bad_calls | error | interrupted
    text: str = ""


def estimate_tokens(messages: list[dict]) -> int:
    return sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4


class Agent:
    def __init__(self, cfg: Config, client: LLMClient, ctx: Ctx, tools: dict[str, Tool],
                 perms: Permissions, ui: Ui | None = None, session: Session | None = None,
                 messages: list[dict] | None = None):
        self.cfg, self.client, self.ctx, self.tools = cfg, client, ctx, tools
        self.perms, self.ui, self.session = perms, ui or Ui(), session
        self.messages: list[dict] = messages or []
        self._saved = len(self.messages)
        self.last_usage: dict = {}
        # A resumed conversation that contains web content stays tainted.
        if any(f"<{UNTRUSTED_TAG}" in str(m.get("content") or "") for m in self.messages):
            ctx.net.tainted = True

    # ---- history -------------------------------------------------------
    def _commit(self) -> None:
        if self.session and self._saved < len(self.messages):
            self.session.append(self.messages[self._saved:])
        self._saved = len(self.messages)

    def _warn_context(self) -> None:
        used = self.last_usage.get("total_tokens") or self.token_estimate()
        if used > 0.8 * self.cfg.context_tokens:
            self.ui.warn(f"context 約已用 {used}/{self.cfg.context_tokens} tokens,建議 /compact 或 /clear")

    def reset(self, session: Session | None) -> None:
        self.messages, self._saved, self.session = [], 0, session
        self.ctx.todos.clear()
        self.ctx.net.reset()

    def set_net_mode(self, mode: str) -> None:
        self.ctx.net.mode = mode
        for name, tool in web_tools().items():
            if mode == "off":
                self.tools.pop(name, None)
            else:
                self.tools[name] = tool

    def system_prompt(self) -> str:
        return build_system_prompt(self.ctx.root, self.perms.mode, self.tools,
                                   self.cfg.tool_call_mode == "text")

    def token_estimate(self) -> int:
        return estimate_tokens([{"content": self.system_prompt()}, *self.messages])

    # ---- one user turn -------------------------------------------------
    def run_turn(self, user_text: str) -> TurnResult:
        self.ctx.net.note_user_text(user_text)
        self.messages.append({"role": "user", "content": user_text})
        sigs: list[str] = []
        bad = 0
        text_mode = self.cfg.tool_call_mode == "text"
        schemas = None if text_mode else [t.schema() for t in self.tools.values()]
        try:
            for _ in range(self.cfg.max_steps):
                try:
                    resp = self.client.chat(
                        [{"role": "system", "content": self.system_prompt()}, *self.messages],
                        schemas, self.ui.token)
                except LLMError as e:
                    self.messages.pop()  # drop the unanswered user message
                    return TurnResult("error", str(e))
                self.last_usage = resp.usage or self.last_usage
                self._warn_context()
                content, calls = resp.content, resp.tool_calls
                if not calls and self.cfg.tool_call_mode in ("auto", "text") \
                        and "<tool_call>" in content:
                    content, calls = extract_text_tool_calls(content)
                if resp.finish_reason == "length":
                    self.ui.warn("輸出因 max_tokens / context 上限被截斷 (finish_reason=length)")
                    if calls:  # truncated call is unreliable
                        calls = []
                        content += "\n[output truncated]"
                if not calls:
                    self.messages.append({"role": "assistant", "content": content})
                    self._commit()
                    return TurnResult("length" if resp.finish_reason == "length" else "ok",
                                      content)
                results, step_bad, looped = self._run_calls(calls, sigs)
                bad = bad + 1 if step_bad == len(calls) else 0
                self._record_step(content, calls, results, text_mode)
                self._commit()
                if looped:
                    return TurnResult("loop", "偵測到重複的相同工具呼叫,已中止。")
                if bad >= MAX_BAD_CALLS:
                    return TurnResult("bad_calls", f"模型連續 {MAX_BAD_CALLS} 次送出無效工具呼叫,已中止。")
            return TurnResult("max_steps", f"已達最大步數 ({self.cfg.max_steps}),已中止。")
        except KeyboardInterrupt:
            del self.messages[self._saved:]
            self.messages.append({"role": "user", "content": user_text})
            self.messages.append({"role": "assistant", "content": "[interrupted by user]"})
            self._commit()
            return TurnResult("interrupted")

    def _record_step(self, content, calls, results, text_mode):
        if text_mode:
            self.messages.append({"role": "assistant", "content": resp_text(content, calls)})
            body = "\n".join(f'<tool_response name="{c.name}">\n{r}\n</tool_response>'
                             for c, r in zip(calls, results, strict=True))
            self.messages.append({"role": "user", "content": body})
            return
        tcs = []
        for c in calls:
            try:
                parse_args(c.arguments)
                a = c.arguments or "{}"
            except ArgError:
                a = "{}"  # keep history valid for server-side templates
            tcs.append({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": a}})
        self.messages.append({"role": "assistant", "content": content or None, "tool_calls": tcs})
        for c, r in zip(calls, results, strict=True):
            self.messages.append({"role": "tool", "tool_call_id": c.id, "content": r})

    # ---- tool execution ------------------------------------------------
    def _run_calls(self, calls: list[ToolCall], sigs: list[str]):
        looped = False
        prepared: list[tuple[Tool | None, dict | None, str | None]] = []
        bad = 0
        for c in calls:
            sig = c.name + ":" + (c.arguments or "").strip()
            try:
                sig = c.name + ":" + json.dumps(parse_args(c.arguments), sort_keys=True)
            except ArgError:
                pass
            sigs.append(sig)
            if len(sigs) >= LOOP_N and len(set(sigs[-LOOP_N:])) == 1:
                looped = True
                prepared.append((None, None, "error: repeated identical tool call; aborted"))
                continue
            tool, args, err = self._prepare(c)
            bad += err is not None and not err.startswith("denied")
            prepared.append((tool, args, err))
        results: list[str] = [""] * len(calls)
        parallel = [i for i, (t, _, e) in enumerate(prepared) if t and e is None
                    and t.kind in ("read", "meta")]
        if len(parallel) > 1 and all(t is None or t.kind in ("read", "meta") or e
                                     for t, _, e in prepared):
            with ThreadPoolExecutor(max_workers=min(8, len(parallel))) as ex:
                futs = {i: ex.submit(self._safe_run, prepared[i][0], prepared[i][1])
                        for i in parallel}
                for i, f in futs.items():
                    results[i] = f.result()
            todo = [i for i in range(len(calls)) if i not in futs]
        else:
            todo = list(range(len(calls)))
        for i in todo:
            tool, args, err = prepared[i]
            if err is not None:
                results[i] = err
                continue
            self.ui.tool_start(tool.name, args)
            ok, why = self.perms.authorize(tool, args, self.ctx)
            results[i] = self._safe_run(tool, args) if ok else why
        for c, r in zip(calls, results, strict=True):
            self.ui.tool_result(c.name, r)
        return results, bad, looped

    def _prepare(self, c: ToolCall):
        if not c.name:
            return None, None, ('error: malformed tool call. Use JSON '
                                '{"name": "...", "arguments": {...}}')
        tool = self.tools.get(c.name)
        if tool is None:
            return None, None, f"error: unknown tool '{c.name}'. Available: {', '.join(self.tools)}"
        try:
            args = parse_args(c.arguments)
        except ArgError as e:
            return tool, None, f"error: {e}"
        args, err = validate_args(tool.parameters, args)
        return (tool, args, f"error: {err}") if err else (tool, args, None)

    def _safe_run(self, tool: Tool, args: dict) -> str:
        try:
            return truncate(tool.run(args, self.ctx))
        except ToolError as e:
            return f"error: {e}"
        except Exception as e:  # never crash the loop on a tool bug
            return f"error: {type(e).__name__}: {e}"

    # ---- /compact ------------------------------------------------------
    def compact(self) -> str:
        if not self.messages:
            return "nothing to compact"
        ask = {"role": "user", "content": "Summarize the conversation so far in under 300 words: "
               "goals, decisions, files touched, open TODOs. Output only the summary."}
        resp = self.client.chat([{"role": "system", "content": self.system_prompt()},
                                 *self._plain(), ask], None, None)
        text = resp.content.strip()
        if self.ctx.net.tainted:  # the summary may carry injected text: keep it marked
            text = wrap_untrusted(text, "compacted conversation")
        summary = {"role": "user", "content": f"[Summary of earlier conversation]\n{text}"}
        self.messages = [summary]
        self._saved = 0  # session file keeps full history; summary appended on next commit
        if self.session:
            self.session.append([{"_compact": 1}, summary])
            self._saved = 1
        return "ok"

    def _plain(self) -> list[dict]:
        """History flattened to plain text so it is valid without tool schemas."""
        out = []
        for m in self.messages:
            if m["role"] == "tool":
                out.append({"role": "user", "content": f"[tool result]\n{truncate(m['content'], 2000)}"})
            elif m.get("tool_calls"):
                names = ", ".join(t["function"]["name"] for t in m["tool_calls"])
                out.append({"role": "assistant", "content": (m.get("content") or "") + f"\n[called: {names}]"})
            else:
                out.append(m)
        return out


def resp_text(content: str, calls: list[ToolCall]) -> str:
    lines = [content] if content else []
    lines += [f'<tool_call>{json.dumps({"name": c.name, "arguments": _safe(c.arguments)})}</tool_call>'
              for c in calls]
    return "\n".join(lines)


def _safe(a: str):
    try:
        return parse_args(a)
    except ArgError:
        return {}
