"""CLI entry: `localcode` (REPL) and `localcode -p "..."` (non-interactive).

Exit codes: 0 ok, 1 runtime/LLM error, 2 usage/config error, 3 agent aborted
(max steps / loop / bad calls), 130 interrupted.
"""

from __future__ import annotations

import atexit
import sys
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console

from . import ops
from .agent import Agent
from .config import Config, home_dir, is_local_endpoint, load_config
from .hw import HW, detect
from .llm import OpenAICompatClient
from .models import LABEL, ModelError, ModelManager, recommend
from .models import search as catalog_search
from .permissions import Permissions
from .rag import BackgroundIndexer, Index, RagError
from .repl import RichUi, handle_result, make_confirm, run_repl
from .sandbox import make_sandbox
from .session import Session
from .tools import Ctx, default_tools
from .webtools import web_tools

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
    allow_host: bool = typer.Option(False, "--allow-host",
                                    help="-p 模式下確認使用 sandbox.mode=host(無容器隔離)"),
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
    if root in (Path.home().resolve(), Path(root.anchor)):
        console.print(f"[yellow]警告:專案根目錄是 {root},工具可存取範圍非常大。建議切到專案目錄。[/]")
        if not interactive or input("仍要繼續? [y/N] ").strip().lower() != "y":
            raise typer.Exit(2)
    if "context_tokens" not in cfg.model_fields_set:
        deploy = ops.deploy_dir(cfg)
        served = (ops.read_env(deploy / ".env") | ops.read_env(deploy / ".env.models"))
        if served.get("CHAT_CTX", "").isdigit():
            cfg.context_tokens = int(served["CHAT_CTX"])

    session = (Session.open(session_id, root) if session_id
               else Session.latest(root) if resume else None)
    if (resume or session_id) and session is None:
        console.print("[red]找不到可接續的 session。[/]")
        raise typer.Exit(2)
    messages = session.load() if session else []
    session = session or Session.new(root)

    tools = default_tools()
    if cfg.network.mode != "off":
        tools.update(web_tools())
    cctx = Ctx(root, cfg)
    if cfg.sandbox.mode == "host":
        console.print("[yellow]警告:sandbox.mode=host,bash 將直接在本機執行(無容器隔離),"
                      "僅套用危險指令黑名單。[/]")
        ok = allow_host or (interactive and input("確認以 host 模式執行 bash? [y/N] ")
                            .strip().lower() == "y")
        if not ok:
            console.print("[red]未確認 host 模式;請改用 docker 沙盒或加 --allow-host。[/]")
            raise typer.Exit(2)
        cctx.sandbox = make_sandbox(cfg, root, host_confirmed=True)
    else:
        cctx.sandbox = make_sandbox(cfg, root)
        if not cctx.sandbox.available():
            console.print("[yellow]警告:Docker 不可用,bash 工具將無法執行"
                          "(不會降級為 host)。執行 `localcode doctor` 檢查。[/]")
    atexit.register(cctx.sandbox.close)
    out_console = Console(stderr=True)
    ui = RichUi(out_console, quiet_tools=not interactive)
    confirm = make_confirm(out_console) if interactive else None
    perms = Permissions(cfg.mode, confirm, auto_bash=allow_bash)
    perms.show = ui.diff
    cctx.net.confirm = confirm
    client = OpenAICompatClient(cfg)
    cctx.index = Index(root, cfg, client)
    cctx.indexer = BackgroundIndexer(cctx.index)
    cctx.on_write.append(cctx.indexer.notify_write)
    if cfg.rag.auto_update and cctx.index.exists():
        cctx.indexer.submit()  # pick up changes made outside localcode
    agent = Agent(cfg, client, cctx, tools, perms, ui, session, messages)
    if interactive:
        if messages:
            console.print(f"[dim]已接續 session {session.id}({len(messages)} 則訊息)[/]")
        code = run_repl(agent, cfg, out_console, lambda: Session.new(root))
        cctx.indexer.stop()
        raise typer.Exit(code)
    res = agent.run_turn(prompt)
    if not cctx.indexer.wait():  # refresh files this run wrote; the rest resumes next time
        cctx.indexer.stop()
    sys.stdout.write("\n")
    handle_result(res, out_console)
    raise typer.Exit(EXIT.get(res.status, 1))


def _cfg_or_exit() -> Config:
    try:
        return load_config(Path.cwd())
    except (ValidationError, ValueError, OSError) as e:
        typer.echo(f"設定錯誤:{e}", err=True)
        raise typer.Exit(2) from None


@app.command()
def init(yes: bool = typer.Option(False, "--yes", "-y", help="全部採用預設值")):
    """互動精靈:產生 ~/.localcode/config.toml 與 deploy/.env。"""
    d = ops.deploy_dir(Config())
    envp, cfgp = d / ".env", home_dir() / "config.toml"
    if (envp.exists() or cfgp.exists()) and not yes and not typer.confirm(
            "設定檔已存在,要覆寫嗎?", default=False):
        raise typer.Exit(0)

    def ask(label, default):
        return default if yes else typer.prompt(label, default=default)

    backend = ask("推論後端 (llama.cpp / vllm)", "llama.cpp")
    if backend not in ("llama.cpp", "vllm"):
        typer.echo("後端只能是 llama.cpp 或 vllm", err=True)
        raise typer.Exit(2)
    a = {
        "backend": backend,
        "gpu": False if yes else typer.confirm("使用 NVIDIA GPU?", default=True),
        "models_dir": ask("模型目錄 (放 .gguf)", str(home_dir() / "models")),
        "chat_file": ask("chat 模型檔名 (.gguf)", "chat.gguf"),
        "embed_file": ask("embedding 模型檔名 (.gguf)", "embed.gguf"),
        "vllm_model": ask("vLLM 模型 (HF repo)", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        "vllm_parser": ask("vLLM --tool-call-parser", "hermes"),
        "ctx": ask("context 長度", "16384"),
        "sandbox": ask("bash 沙盒 (docker / host)", "docker"),
    }
    if not str(a["ctx"]).isdigit():
        typer.echo("context 長度必須是整數", err=True)
        raise typer.Exit(2)
    if a["sandbox"] not in ("docker", "host"):
        typer.echo("沙盒只能是 docker 或 host", err=True)
        raise typer.Exit(2)
    ops.write_private(envp, ops.render_env(a))
    ops.write_private(cfgp, ops.render_config(a))
    typer.echo(f"已寫入 {cfgp} 與 {envp}。下一步:docker build -t localcode-sandbox "
               f"{d / 'sandbox'};localcode up;localcode doctor")
    if not yes and typer.confirm("現在要挑選、下載並切換模型嗎?(與 `localcode model` 同一流程)",
                                 default=False):
        model_wizard(_cfg_or_exit())


@app.command()
def up(search: bool = typer.Option(False, "--search", help="同時啟動 SearXNG")):
    """啟動推論服務(docker compose,只綁 127.0.0.1)。"""
    rc, out = ops.compose_up(_cfg_or_exit(), search, ops.passthrough_runner)
    typer.echo(out)
    raise typer.Exit(0 if rc == 0 else 1)


@app.command()
def down():
    """停止所有 localcode 服務。"""
    rc, out = ops.compose_down(_cfg_or_exit(), ops.passthrough_runner)
    typer.echo(out)
    raise typer.Exit(0 if rc == 0 else 1)


@app.command()
def doctor():
    """檢查 Docker、服務、tool calling、ripgrep、git,並給修復建議。"""
    cfg = _cfg_or_exit()
    checks = ops.run_doctor(cfg, OpenAICompatClient(cfg))
    typer.echo(ops.format_checks(checks))
    raise typer.Exit(1 if any(c.status == "fail" for c in checks) else 0)


# ---- model management ----------------------------------------------------------
model_app = typer.Typer(help="模型管理:recommend / search / pull / list / use / rm / import")
app.add_typer(model_app, name="model")


def _mgr() -> ModelManager:
    from rich.progress import BarColumn, DownloadColumn, Progress, TransferSpeedColumn

    prog = Progress("[progress.description]{task.description}", BarColumn(), DownloadColumn(),
                    TransferSpeedColumn(), transient=True)
    tasks: dict[str, int] = {}

    def on_progress(label: str, done: int, total: int) -> None:
        if label not in tasks:
            tasks[label] = prog.add_task(label[:40], total=total or None)
            prog.start()
        prog.update(tasks[label], completed=done, total=total or None)

    return ModelManager(_cfg_or_exit(), say=typer.echo, on_progress=on_progress)


def _hw(mgr: ModelManager) -> HW:
    hw = detect(mgr.dir)
    for attr, label in (("ram_gb", "RAM (GB)"), ("disk_gb", "可用磁碟 (GB)")):
        if attr in hw.missing:
            setattr(hw, attr, float(typer.prompt(f"無法偵測 {label},請手動輸入", default="16")))
    if hw.kind == "cpu" and hw.vram_gb <= 0 and "LOCALCODE_VRAM_GB" not in __import__("os").environ:
        typer.echo("(未偵測到 GPU;可用環境變數 LOCALCODE_VRAM_GB 覆寫)")
    return hw


def _print_recs(recs) -> None:
    for r in recs:
        mark = {"ok": "✓", "tight": "~", "no": "✗"}[r.verdict]
        typer.echo(f"{mark} [{r.entry.role}] {r.entry.id} ({r.quant}) — {LABEL[r.verdict]}:{r.reason}")


@model_app.command("recommend")
def model_recommend(ctx: int = typer.Option(0, "--ctx", help="context 長度(預設用模型建議值)")):
    """依硬體估算(模型檔 + KV cache + overhead)標示放得下 / 勉強 / 放不下。"""
    m = _mgr()
    hw = _hw(m)
    typer.echo(f"硬體:{hw.kind} {hw.name} VRAM={hw.vram_gb:.0f}GB RAM={hw.ram_gb:.0f}GB "
               f"磁碟={hw.disk_gb:.0f}GB")
    _print_recs(recommend(hw, m.catalog, m.cfg.backend, ctx or None))


@model_app.command("search")
def model_search(query: str):
    """搜尋 catalog。"""
    for e in catalog_search(_mgr().catalog, query):
        typer.echo(f"{e.id}  [{e.role}]  {e.title}  repo={e.hf_repo}  quants={','.join(e.quants)}")


@model_app.command("pull")
def model_pull(model_id: str, quant: str = typer.Option(None, "--quant"),
               allow_unsafe_format: bool = typer.Option(False, "--allow-unsafe-format",
                                                        help="允許 vLLM 下載 .bin/.pt/.pkl(有風險)")):
    """下載模型(斷點續傳、SHA256 驗證、網域白名單)。"""
    try:
        rec = _mgr().pull(model_id, quant, allow_unsafe_format)
    except ModelError as e:
        typer.echo(f"錯誤:{e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"完成:{rec['id']} → {rec['dir']}")


@model_app.command("list")
def model_list():
    """列出已安裝模型與目前使用中的模型。"""
    m = _mgr()
    used = set(m.state().values())
    for i, r in m.registry().items():
        typer.echo(f"{'*' if i in used else ' '} {i}  [{r['role']}] {r['format']} {r['quant']}")


@model_app.command("use")
def model_use(model_id: str, ctx: int = typer.Option(0, "--ctx"),
              force: bool = typer.Option(False, "--force")):
    """切換模型:相容性檢查 → 重啟對應服務 → healthcheck + tool calling 測試 → 失敗自動回滾。"""
    m = _mgr()
    try:
        typer.echo(m.use(model_id, ctx or None, force, None if force else _hw(m)))
    except ModelError as e:
        typer.echo(f"錯誤:{e}", err=True)
        raise typer.Exit(1) from None


@model_app.command("rm")
def model_rm(model_id: str, force: bool = typer.Option(False, "--force")):
    """刪除已安裝模型。"""
    try:
        _mgr().rm(model_id, force)
    except ModelError as e:
        typer.echo(f"錯誤:{e}", err=True)
        raise typer.Exit(1) from None


@model_app.command("import")
def model_import(path: Path, model_id: str = typer.Option(..., "--id"),
                 role: str = typer.Option("chat", "--role"), pooling: str = typer.Option("mean"),
                 parser: str = typer.Option("", "--parser", help="vLLM tool-call parser"),
                 no_tools: bool = typer.Option(False, "--no-tool-calling"),
                 allow_unsafe_format: bool = typer.Option(False, "--allow-unsafe-format")):
    """匯入本機模型檔(.gguf,或 vLLM 的 safetensors 目錄)。"""
    try:
        _mgr().import_model(path, model_id, role, pooling, not no_tools, parser,
                            allow_unsafe_format)
    except (ModelError, OSError) as e:
        typer.echo(f"錯誤:{e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"已匯入 {model_id}")


def model_wizard(cfg: Config) -> None:
    """Shared by `init`: recommend -> pull (if missing) -> use. Same flow as `localcode model`."""
    m = ModelManager(cfg, say=typer.echo)
    hw = _hw(m)
    _print_recs([r for r in recommend(hw, m.catalog, cfg.backend) if r.verdict != "no"])
    for role in ("chat", "embedding"):
        mid = typer.prompt(f"{role} 模型 id(留空略過)", default="", show_default=False)
        if not mid:
            continue
        try:
            if mid not in m.registry():
                m.pull(mid)
            typer.echo(m.use(mid, hw=hw))
        except ModelError as e:
            typer.echo(f"錯誤:{e}", err=True)


@app.command("index")
def index_cmd(rebuild: bool = typer.Option(False, "--rebuild", help="丟棄現有索引重新建立"),
              status: bool = typer.Option(False, "--status", help="只顯示索引狀態"),
              root: Path = typer.Option(Path("."), "--root", help="專案根目錄")):
    """建立 / 更新本機程式碼索引(.localcode/index.db),可中斷後續傳。"""
    root = root.expanduser().resolve()
    try:
        cfg = load_config(root)
        idx = Index(root, cfg, OpenAICompatClient(cfg))
        if status:
            typer.echo(idx.status())
            return
        typer.echo(str(idx.update(rebuild=rebuild, say=typer.echo)))
    except (ValidationError, ValueError) as e:
        typer.echo(f"設定錯誤:{e}", err=True)
        raise typer.Exit(2) from None
    except KeyboardInterrupt:
        typer.echo("已中斷;再次執行即可續傳。", err=True)
        raise typer.Exit(130) from None
    except (RagError, OSError) as e:
        typer.echo(f"錯誤:{e}", err=True)
        raise typer.Exit(1) from None
