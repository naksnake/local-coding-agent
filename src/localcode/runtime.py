"""Start-up shared by the terminal and web front ends: safety checks and agent assembly."""

from __future__ import annotations

import atexit
import signal
import sys
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError
from rich.console import Console

from . import ops
from .agent import Agent, Ui
from .config import Config, is_local_endpoint, load_config
from .gitrepo import Git, git_tools
from .llm import LLMClient, OpenAICompatClient
from .permissions import Confirm, Permissions
from .rag import BackgroundIndexer, Index
from .sandbox import Runner, default_runner, make_sandbox
from .session import Session
from .tools import Ctx, default_tools
from .webtools import web_tools


class StartupError(Exception):
    """Configuration or safety problem; the process should exit with code 2."""


def _yes(question: str) -> bool:
    return input(question).strip().lower() == "y"


def prepare(root: Path, mode: str | None, interactive: bool, allow_host: bool,
            console: Console) -> tuple[Path, Config]:
    """Load config and get the confirmations that weaken a safety default."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise StartupError(f"根目錄不存在:{root}")
    try:
        cfg = load_config(root)
        if mode:
            cfg = Config.model_validate({**cfg.model_dump(exclude_unset=True), "mode": mode})
    except (ValidationError, ValueError, OSError) as e:
        raise StartupError(f"設定錯誤:{e}") from None
    url = cfg.chat.base_url
    if not is_local_endpoint(url, cfg.allowed_hosts):
        console.print(f"警告:推論端點 {url} 不是 localhost 或 allowed_hosts 內的位址,"
                      "對話內容將送往該主機。", style="yellow", markup=False)
        if not interactive:
            raise StartupError("非互動模式拒絕連線;請在 ~/.localcode/config.toml 設定 allowed_hosts。")
        if not _yes("仍要繼續? [y/N] "):
            raise StartupError("已取消。")
    if root in (Path.home().resolve(), Path(root.anchor)):
        console.print(f"警告:專案根目錄是 {root},工具可存取範圍非常大。建議切到專案目錄。",
                      style="yellow", markup=False)
        if not interactive or not _yes("仍要繼續? [y/N] "):
            raise StartupError("請用 --root 指定專案目錄。")
    if cfg.sandbox.mode == "host":
        console.print("警告:sandbox.mode=host,bash 將直接在本機執行(無容器隔離),僅套用危險指令黑名單。",
                      style="yellow")
        if not (allow_host or (interactive and _yes("確認以 host 模式執行 bash? [y/N] "))):
            raise StartupError("未確認 host 模式;請改用 docker 沙盒或加 --allow-host。")
    if "context_tokens" not in cfg.model_fields_set:
        deploy = ops.deploy_dir(cfg)
        served = ops.read_env(deploy / ".env") | ops.read_env(deploy / ".env.models")
        if served.get("CHAT_CTX", "").isdigit():
            cfg.context_tokens = int(served["CHAT_CTX"])
    return root, cfg


def pick_session(root: Path, resume: bool, session_id: str | None) -> tuple[Session, list[dict]]:
    found = (Session.open(session_id, root) if session_id
             else Session.latest(root) if resume else None)
    if (resume or session_id) and found is None:
        raise StartupError("找不到可接續的 session。")
    return (found, found.load()) if found else (Session.new(root), [])


def build_agent(root: Path, cfg: Config, ui: Ui, confirm: Confirm | None, session: Session,
                messages: list[dict], *, auto_bash: bool = False,
                auto_commit: bool = False,
                show: Callable[[str], None] | None = None, client: LLMClient | None = None,
                runner: Runner = default_runner) -> Agent:
    """Wire everything together. `prepare` must have approved host mode already."""
    ctx = Ctx(root, cfg)
    ctx.sandbox = make_sandbox(cfg, root, host_confirmed=True, runner=runner)
    atexit.register(ctx.sandbox.close)
    tools = default_tools()
    if cfg.network.mode != "off":
        tools.update(web_tools())
    if Git(root, cfg).is_repo():
        tools.update(git_tools())
    perms = Permissions(cfg.mode, confirm, auto_bash=auto_bash)
    perms.auto_commit = auto_commit
    perms.show = show
    ctx.net.confirm = confirm
    raw = OpenAICompatClient(cfg)
    ctx.index = Index(root, cfg, raw)
    ctx.indexer = BackgroundIndexer(ctx.index)
    ctx.on_write.append(ctx.indexer.notify_write)
    if cfg.rag.auto_update and ctx.index.exists():
        ctx.indexer.submit()  # pick up changes made outside localcode
    return Agent(cfg, client or raw, ctx, tools, perms, ui, session, messages)


def exit_on_signals() -> None:
    """SIGTERM / a closed terminal must still run atexit, which removes the sandbox container."""
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda n, _: sys.exit(128 + n))


def is_tty() -> bool:
    return sys.stdin.isatty()
