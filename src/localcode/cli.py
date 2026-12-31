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

from . import ops
from .autoconf import Plan, format_plan, make_plan
from .config import Config, home_dir, load_config
from .hw import HW, describe, detect
from .llm import OpenAICompatClient
from .models import LABEL, ModelError, ModelManager, recommend
from .models import search as catalog_search
from .rag import Index, RagError
from .repl import RichUi, handle_result, make_confirm, run_repl
from .runtime import StartupError, build_agent, exit_on_signals, is_tty, pick_session, prepare
from .session import Session

app = typer.Typer(add_completion=False, help="localcode — 本地版 agentic coding assistant")
EXIT = {"ok": 0, "length": 0, "error": 1, "max_steps": 3, "loop": 3, "bad_calls": 3,
        "interrupted": 130}


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    prompt: str = typer.Option(None, "-p", "--print", help="非互動模式:執行單一提示後離開"),
    resume: bool = typer.Option(False, "--resume", "-r", help="接續此專案最近一次 session"),
    session_id: str = typer.Option(None, "--session", help="接續指定 session id"),
    mode: str = typer.Option(None, "--mode", help="ask | auto-edit | plan"),
    allow_bash: bool = typer.Option(False, "--allow-bash",
                                    help="-p 模式下不詢問直接允許 bash(請自行承擔風險)"),
    allow_commit: bool = typer.Option(False, "--allow-commit",
                                      help="-p 模式下不詢問直接允許 git 提交與開分支"),
    root: Path = typer.Option(Path("."), "--root", help="專案根目錄"),
    allow_host: bool = typer.Option(False, "--allow-host",
                                    help="-p 模式下確認使用 sandbox.mode=host(無容器隔離)"),
):
    if ctx.invoked_subcommand:
        return
    console = Console(stderr=True)
    interactive = prompt is None
    if interactive and not is_tty():
        console.print("[red]stdin 不是終端機;請用 -p 指定提示。[/]")
        raise typer.Exit(2)
    try:
        root, cfg = prepare(root, mode, interactive, allow_host, console)
        session, messages = pick_session(root, resume, session_id)
    except StartupError as e:
        console.print(str(e), style="red", markup=False)
        raise typer.Exit(2) from None
    exit_on_signals()
    ui = RichUi(console, quiet_tools=not interactive)
    agent = build_agent(root, cfg, ui, make_confirm(console) if interactive else None, session,
                        messages, auto_bash=allow_bash, auto_commit=allow_commit, show=ui.diff)
    ctx_ = agent.ctx
    if cfg.sandbox.mode == "docker" and not ctx_.sandbox.available():
        console.print("[yellow]警告:Docker 不可用,bash 工具將無法執行"
                      "(不會降級為 host)。執行 `localcode doctor` 檢查。[/]")
    if interactive:
        if messages:
            console.print(f"[dim]已接續 session {session.id}({len(messages)} 則訊息)[/]")
        code = run_repl(agent, cfg, console, lambda: Session.new(root))
        ctx_.indexer.stop()
        raise typer.Exit(code)
    res = agent.run_turn(prompt)
    if not ctx_.indexer.wait():  # refresh files this run wrote; the rest resumes next time
        ctx_.indexer.stop()
    sys.stdout.write("\n")
    handle_result(res, console)
    raise typer.Exit(EXIT.get(res.status, 1))


@app.command()
def web(port: int = typer.Option(8765, "--port", help="本機連接埠(0 = 自動)"),
        open_browser: bool = typer.Option(False, "--open", help="自動開啟瀏覽器"),
        resume: bool = typer.Option(False, "--resume", "-r", help="接續此專案最近一次 session"),
        mode: str = typer.Option(None, "--mode", help="ask | auto-edit | plan"),
        root: Path = typer.Option(Path("."), "--root", help="專案根目錄"),
        allow_host: bool = typer.Option(False, "--allow-host",
                                        help="確認使用 sandbox.mode=host(無容器隔離)")):
    """啟動瀏覽器介面(只綁 127.0.0.1,需要啟動時印出的權杖網址)。"""
    from .webui import WebApp, serve

    console = Console(stderr=True)
    try:
        root, cfg = prepare(root, mode, is_tty(), allow_host, console)
        session, messages = pick_session(root, resume, None)
    except StartupError as e:
        console.print(str(e), style="red", markup=False)
        raise typer.Exit(2) from None
    exit_on_signals()
    try:
        server = serve(WebApp(root, cfg, session, messages), port)
    except OSError as e:
        console.print(f"無法使用連接埠 {port}:{e.strerror}(可用 --port 換一個)", style="red")
        raise typer.Exit(1) from None
    typer.echo(f"localcode web:{server.url}\n(網址含權杖,請勿分享;Ctrl+C 結束)")
    if open_browser:
        import webbrowser

        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.app.shutdown()
        typer.echo("已結束。")


def _cfg_or_exit() -> Config:
    try:
        return load_config(Path.cwd())
    except (ValidationError, ValueError, OSError) as e:
        typer.echo(f"設定錯誤:{e}", err=True)
        raise typer.Exit(2) from None


def _customize(a: dict) -> dict:
    """Manual answers, starting from the detected recommendation."""
    a = dict(a)
    a["backend"] = typer.prompt("推論後端 (llama.cpp / vllm)", default=a["backend"])
    if a["backend"] not in ("llama.cpp", "vllm"):
        raise StartupError("後端只能是 llama.cpp 或 vllm")
    before = a["accel"]
    a["accel"] = "cuda" if a["backend"] == "vllm" else typer.prompt(
        "GPU 加速 (cuda = NVIDIA / vulkan = AMD / cpu)", default=a["accel"])
    if a["accel"] not in ("cuda", "vulkan", "cpu"):
        raise StartupError("GPU 加速只能是 cuda、vulkan 或 cpu")
    if a["accel"] != before:
        a["chat_ngl"] = a["embed_ngl"] = 0 if a["accel"] == "cpu" else 99
    a["ctx"] = typer.prompt("context 長度", default=a["ctx"])
    if not str(a["ctx"]).isdigit() or int(a["ctx"]) < 2048:
        raise StartupError("context 長度必須是 2048 以上的整數")
    a["models_dir"] = typer.prompt("模型目錄 (放 .gguf)", default=a["models_dir"])
    if a["backend"] == "vllm":
        a["vllm_model"] = typer.prompt("vLLM 模型 (HF repo)", default=a["vllm_model"])
        a["vllm_parser"] = typer.prompt("vLLM --tool-call-parser", default=a["vllm_parser"])
    a["sandbox"] = typer.prompt("bash 沙盒 (docker / host)", default=a["sandbox"])
    if a["sandbox"] not in ("docker", "host"):
        raise StartupError("沙盒只能是 docker 或 host")
    return a


def _show_plan(m: ModelManager, ask: bool) -> Plan:
    hw = _hw(m, ask)
    plan = make_plan(hw, m.catalog)
    typer.echo(describe(hw) + "\n\n建議設定\n" + format_plan(plan))
    return plan


@app.command()
def hw():
    """偵測 NVIDIA / AMD / Apple 硬體並顯示建議設定(不會修改任何東西)。"""
    plan = _show_plan(ModelManager(_cfg_or_exit()), ask=False)
    if plan.chat:
        typer.echo(f"\n不用 Docker、自行啟動模型的指令:\n  {plan.host_command()}")
    typer.echo("\n套用這些設定:localcode init")


@app.command()
def init(yes: bool = typer.Option(False, "--yes", "-y", help="不詢問,直接套用偵測到的建議設定"),
         models: bool = typer.Option(False, "--models", help="同時下載並啟用建議的模型")):
    """偵測硬體後自動產生 ~/.localcode/config.toml 與 deploy/.env。"""
    d = ops.deploy_dir(Config())
    envp, cfgp = d / ".env", home_dir() / "config.toml"
    plan = _show_plan(ModelManager(Config(), say=typer.echo), ask=not yes)
    typer.echo("")
    if (envp.exists() or cfgp.exists()) and not yes and not typer.confirm(
            "設定檔已存在,要覆寫嗎?", default=False):
        raise typer.Exit(0)
    a, custom = plan.answers(), False
    if not yes:
        choice = typer.prompt("套用以上建議? [y = 套用 / c = 自訂 / n = 取消]", default="y").strip().lower()
        if choice not in ("y", "c"):
            raise typer.Exit(0)
        custom = choice == "c"
    try:
        a = _customize(a) if custom else a
    except StartupError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    ops.write_private(envp, ops.render_env(a))
    ops.write_private(cfgp, ops.render_config(a))
    typer.echo(f"已寫入 {cfgp} 與 {envp}。")
    if plan.accel == "host" and not custom:
        typer.echo(f"請在主機啟動模型(Docker 無法使用 Metal):\n  {plan.host_command()}")
        return
    cfg = _cfg_or_exit()
    if custom:
        if typer.confirm("現在要挑選、下載並切換模型嗎?", default=False):
            model_wizard(cfg)
        return
    chosen = [r for r in (plan.chat, plan.embed) if r]
    size = sum(r.weights_gb for r in chosen)
    if chosen and (models or (not yes and typer.confirm(
            f"現在下載並啟用建議的模型(約 {size:.1f} GB)?", default=False))):
        m = _mgr()
        try:
            for r in chosen:
                if r.entry.id not in m.registry() or m.registry()[r.entry.id]["quant"] != r.quant:
                    m.pull(r.entry.id, r.quant)
                typer.echo(m.use(r.entry.id, plan.ctx if r.entry.role == "chat" else None,
                                 hw=plan.hw))
        except ModelError as e:
            typer.echo(f"錯誤:{e}", err=True)
            raise typer.Exit(1) from None
        typer.echo("完成。執行 localcode doctor 檢查。")
        return
    ids = " 與 ".join(f"localcode model pull {r.entry.id} --quant {r.quant}" for r in chosen)
    typer.echo("下一步:\n  1. docker build -t localcode-sandbox " + str(d / "sandbox")
               + (f"\n  2. {ids}" if ids else "")
               + "".join(f"\n  {i}. localcode model use {r.entry.id}"
                         + (f" --ctx {plan.ctx}" if r.entry.role == "chat" else "")
                         for i, r in enumerate(chosen, 3))
               + "\n  最後:localcode doctor")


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


def _hw(mgr: ModelManager, ask: bool = True) -> HW:
    hw = detect(mgr.dir)
    for attr, label in (("ram_gb", "RAM (GB)"), ("disk_gb", "可用磁碟 (GB)")):
        if attr in hw.missing and not ask:
            setattr(hw, attr, 16.0)
        elif attr in hw.missing:
            setattr(hw, attr, float(typer.prompt(f"無法偵測 {label},請手動輸入", default="16")))
    if hw.kind == "cpu":
        typer.echo("(未偵測到可用 GPU;偵測有誤時可設 LOCALCODE_GPU_VENDOR=nvidia|amd 與 "
                   "LOCALCODE_VRAM_GB 覆寫)")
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
    typer.echo(describe(hw))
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
