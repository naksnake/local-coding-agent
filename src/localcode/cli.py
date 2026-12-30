"""CLI entry: `localcode` (REPL) and `localcode -p "..."` (non-interactive).

Exit codes: 0 ok, 1 runtime/LLM error, 2 usage/config error, 3 agent aborted
(max steps / loop / bad calls), 130 interrupted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console

from .agent import Agent
from .config import Config, is_local_endpoint, load_config
from .llm import OpenAICompatClient
from .permissions import Permissions
from .repl import RichUi, handle_result, make_confirm, run_repl
from .session import Session
from .tools import Ctx, default_tools

app = typer.Typer(add_completion=False, help="localcode — 本地版 agentic coding assistant")
EXIT = {"ok": 0, "length": 0, "error": 1, "max_steps": 3, "loop": 3, "bad_calls": 3,
        "interrupted": 130}


def check_endpoint(cfg: Config, interactive: bool, console: Console) -> bool:
    url = cfg.chat.base_url
    if is_local_endpoint(url, cfg.allowed_hosts):
        return True
    console.print(f"[yellow]警告:推論端點 {url} 不是 localhost 或 allowed_hosts 內的位址,"
                  "對話內容將送往該主機。[/]")
    if not interactive:
        console.print("[red]非互動模式拒絕連線;請在 ~/.localcode/config.toml 設定 "
                      "allowed_hosts。[/]")
        return False
    return input("仍要繼續? [y/N] ").strip().lower() == "y"


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prompt: str = typer.Option(None, "-p", "--print", help="非互動模式:執行單一提示後離開"),
    resume: bool = typer.Option(False, "--resume", "-r", help="接續此專案最近一次 session"),
    session_id: str = typer.Option(None, "--session", help="接續指定 session id"),
    mode: str = typer.Option(None, "--mode", help="ask | auto-edit | plan"),
    allow_bash: bool = typer.Option(False, "--allow-bash",
                                    help="-p 模式下不詢問直接允許 bash(請自行承擔風險)"),
    root: Path = typer.Option(Path("."), "--root", help="專案根目錄"),
):
    if ctx.invoked_subcommand:
        return
    console = Console(stderr=True)
    root = root.expanduser().resolve()
    if not root.is_dir():
        console.print(f"[red]根目錄不存在:{root}[/]")
        raise typer.Exit(2)
    try:
        cfg = load_config(root)
        if mode:
            cfg = Config.model_validate({**cfg.model_dump(), "mode": mode})
    except (ValidationError, ValueError, OSError) as e:
        console.print(f"[red]設定錯誤:{e}[/]")
        raise typer.Exit(2) from None
    interactive = prompt is None
    if interactive and not sys.stdin.isatty():
        console.print("[red]stdin 不是終端機;請用 -p 指定提示。[/]")
        raise typer.Exit(2)
    if not check_endpoint(cfg, interactive, console):
        raise typer.Exit(2)

    session = (Session.open(session_id, root) if session_id
               else Session.latest(root) if resume else None)
    if (resume or session_id) and session is None:
        console.print("[red]找不到可接續的 session。[/]")
        raise typer.Exit(2)
    messages = session.load() if session else []
    session = session or Session.new(root)

    tools = default_tools()
    out_console = Console(stderr=True)
    ui = RichUi(out_console, quiet_tools=not interactive)
    perms = Permissions(cfg.mode, make_confirm(out_console) if interactive else None,
                        auto_bash=allow_bash)
    agent = Agent(cfg, OpenAICompatClient(cfg), Ctx(root, cfg), tools, perms, ui, session,
                  messages)
    if interactive:
        if messages:
            console.print(f"[dim]已接續 session {session.id}({len(messages)} 則訊息)[/]")
        raise typer.Exit(run_repl(agent, cfg, out_console, lambda: Session.new(root)))
    res = agent.run_turn(prompt)
    sys.stdout.write("\n")
    handle_result(res, out_console)
    raise typer.Exit(EXIT.get(res.status, 1))
