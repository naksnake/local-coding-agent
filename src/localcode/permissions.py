"""Permission policy: modes ask / auto-edit / plan."""

from __future__ import annotations

import shlex
from collections.abc import Callable

from .tools import Ctx, Tool, ToolError

# confirm(title, detail) -> "y" | "n" | "always"
Confirm = Callable[[str, str], str]


class Permissions:
    def __init__(self, mode: str = "ask", confirm: Confirm | None = None,
                 auto_bash: bool = False):
        self.mode = mode
        self.confirm = confirm
        self.auto_bash = auto_bash  # non-interactive only: allow bash without prompting
        self.always: set[str] = set()
        self.show: Callable[[str], None] | None = None  # prints diffs of auto-approved writes

    @staticmethod
    def _key(tool: Tool, args: dict) -> str:
        if tool.name == "bash":
            try:
                first = shlex.split(args.get("command", ""))[0]
            except (ValueError, IndexError):
                return "bash:<unparsed>"
            return f"bash:{first}"
        return tool.name

    def authorize(self, tool: Tool, args: dict, ctx: Ctx) -> tuple[bool, str]:
        if tool.kind in ("read", "meta", "net"):  # net tools enforce NetState's own policy
            return True, ""
        if self.mode == "plan":
            return False, ("plan mode: writes and commands are disabled. "
                           "Describe the plan instead; the user can switch with /mode.")
        try:
            detail = tool.preview(args, ctx)
        except ToolError as e:
            return False, f"error: {e}"
        key = self._key(tool, args)
        # Taint: with web content in context, every write/command needs a fresh human yes.
        tainted = ctx.net.tainted
        if not tainted and (key in self.always
                            or (tool.kind == "write" and self.mode == "auto-edit")):
            if tool.kind == "write" and self.show:
                self.show(detail)
            return True, ""
        if self.confirm is None:
            if tainted:
                return False, ("denied: web content is in context, so writes and commands need "
                               "interactive confirmation (/clear resets this)")
            if tool.kind == "exec" and self.auto_bash:
                return True, ""
            return False, "denied: no interactive confirmation available (non-interactive mode)"
        title = f"{tool.name}(context 含網頁內容,需人工確認)" if tainted else tool.name
        ans = (self.confirm(title, detail) or "n").strip().lower()
        if ans in ("a", "always"):
            if tainted or (tool.kind == "exec" and key == "bash:<unparsed>"):
                return True, ""
            self.always.add(key)
            return True, ""
        if ans in ("y", "yes"):
            return True, ""
        return False, "denied by user"
