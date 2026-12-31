"""Tool-call argument parsing, validation and `<tool_call>` text fallback."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass


class ArgError(Exception):
    pass


@dataclass
class ToolCall:
    name: str
    arguments: str  # raw JSON string
    id: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = "call_" + uuid.uuid4().hex[:12]


_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)


def parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    s = (raw or "").strip()
    if not s:
        return {}
    m = _FENCE.match(s)
    if m:
        s = m.group(1)
    try:
        v = json.loads(s)
        if isinstance(v, str):  # double-encoded
            v = json.loads(v)
    except json.JSONDecodeError as e:
        raise ArgError(
            f"invalid JSON arguments ({e.msg} at pos {e.pos}). "
            "Resend the call with one valid JSON object."
        ) from None
    if not isinstance(v, dict):
        raise ArgError("arguments must be a JSON object")
    return v


def validate_args(schema: dict, args: dict) -> tuple[dict, str | None]:
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if args.get(k) is None]
    if missing:
        return args, f"missing required argument(s): {', '.join(missing)}"
    out = {}
    for k, v in args.items():
        if k not in props:
            continue  # ignore extras
        t = props[k].get("type")
        if v is None:
            continue
        if t == "string" and isinstance(v, (int, float)) and not isinstance(v, bool):
            v = str(v)
        elif t == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
            v = int(v)
        elif t == "boolean" and isinstance(v, str) and v.lower() in ("true", "false"):
            v = v.lower() == "true"
        ok = {
            "string": isinstance(v, str),
            "integer": isinstance(v, int) and not isinstance(v, bool),
            "boolean": isinstance(v, bool),
            "array": isinstance(v, list),
            "object": isinstance(v, dict),
        }.get(t, True)
        if not ok:
            return args, f"argument '{k}' must be of type {t}"
        out[k] = v
    return out, None


_TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.S)


def _bare_json_calls(text: str, known: set[str]) -> list[ToolCall]:
    """Some local models print the call as plain JSON instead of using tags. Accept it only when
    the whole reply is such JSON (optionally fenced, one object per line) naming a known tool."""
    body = text.strip()
    m = _FENCE.match(body)
    if m:
        body = m.group(1).strip()
    if not body.startswith("{"):
        return []
    try:
        objs = [json.loads(body)]
    except json.JSONDecodeError:
        try:
            objs = [json.loads(ln) for ln in body.splitlines() if ln.strip()]
        except json.JSONDecodeError:
            return []
    calls = []
    for d in objs:
        args = d.get("arguments", d.get("parameters")) if isinstance(d, dict) else None
        if not isinstance(args, dict) or d.get("name") not in known or set(d) - {
                "name", "arguments", "parameters", "id", "type"}:
            return []
        calls.append(ToolCall(d["name"], json.dumps(args)))
    return calls


def extract_text_tool_calls(text: str, known: set[str] | None = None) -> tuple[str, list[ToolCall]]:
    """Parse `<tool_call>{"name":..., "arguments":{...}}</tool_call>` blocks.

    Malformed blocks become ToolCall(name="") so the agent can report the error.
    Without tags, a reply that is nothing but JSON calls to `known` tools is accepted too.
    """
    if "<tool_call>" not in text:
        calls = _bare_json_calls(text, known) if known else []
        return ("", calls) if calls else (text, [])
    calls: list[ToolCall] = []
    for m in _TC_RE.finditer(text):
        body = m.group(1)
        mm = _FENCE.match(body)
        if mm:
            body = mm.group(1)
        try:
            d = json.loads(body)
            name = d["name"]
            a = d.get("arguments", d.get("parameters", {}))
            calls.append(ToolCall(name, a if isinstance(a, str) else json.dumps(a)))
        except (json.JSONDecodeError, KeyError, TypeError):
            calls.append(ToolCall("", body))
    return _TC_RE.sub("", text).strip(), calls
