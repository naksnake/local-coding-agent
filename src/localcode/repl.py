"""Interactive REPL and rich UI."""

from __future__ import annotations

import json
import sys

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.syntax import Syntax

from .agent import Agent, TurnResult, Ui
from .config import Config, home_dir
from .gitrepo import Git, GitError, format_status, git_tools
from .llm import LLMError
from .net import clean_ctrl, visible

HELP = """\
/help          顯示說明
/clear         清除對話並開新 session
/mode [m]      顯示或切換模式 (ask | auto-edit | plan)
/git [init]    Git 狀態;init 建立 repository
/diff [檔案]   顯示未提交的變更
/commit [訊息] 提交變更(省略訊息則由模型產生,提交前會確認)
/branch [名稱] 列出、切換或建立分支
/push          推送目前分支(不會 force)
/tokens        顯示目前 context 估計用量
/index [動作]  建立 / 更新程式碼索引(背景執行);status | rebuild
/compact       用模型摘要壓縮對話
/model [id]    顯示或切換模型(同 `localcode model use`)
/net [m]       顯示或切換聯網模式 (off | ask | allowlist)
/exit          離開
輸入:Enter 送出;行尾加 \\ 或按 Alt+Enter 換行;Ctrl+C 中斷。"""

STATUS_MSG = {
    "max_steps": "已達最大步數", "loop": "偵測到重複工具呼叫", "bad_calls": "無效工具呼叫過多",
}


class RichUi(Ui):
    def __init__(self, console: Console, out=None, quiet_tools: bool = False):
        self.c = console
        self.out = out or sys.stdout
        self.quiet = quiet_tools
        self._streamed = False

    def token(self, s):
        s = clean_ctrl(s)  # model output may echo terminal escapes from web pages / files
        self.out.write(s)
        self.out.flush()
        self._streamed = True

    def info(self, s):
        self.c.print(s, style="dim", markup=False, highlight=False)

    def warn(self, s):
        self.c.print(f"⚠ {s}", style="yellow", markup=False, highlight=False)

    def diff(self, detail: str) -> None:
        show_detail(self.c, detail)

    def tool_start(self, name, args, id=""):
        if self._streamed:
            self.out.write("\n")
            self._streamed = False
        short = json.dumps(args, ensure_ascii=False)
        self.c.print(f"▶ {name} {short[:160]}", style="cyan", markup=False, highlight=False)

    def tool_result(self, name, text, id=""):
        if self.quiet:
            return
        lines = clean_ctrl(text).strip().splitlines()
        if name == "bash":  # the end matters: failures and the exit code are there
            keep = 3 if text.rstrip().endswith("[exit code 0]") else 15
            if len(lines) > keep + 1:
                lines = [f"... ({len(lines) - keep} 行省略)", *lines[-keep:]]
        elif name != "todo_write":
            lines = lines[:3]
        self.c.print("  " + "\n  ".join(x[:160] for x in lines), style="dim", markup=False,
                     highlight=False)


def show_detail(console: Console, detail: str) -> None:
    """Print a diff / command with control characters visible, so nothing can hide."""
    detail = visible(detail)
    if detail.lstrip().startswith(("---", "(new file")):
        console.print(Syntax(detail, "diff", theme="ansi_dark"))
    else:
        console.print(detail, markup=False, highlight=False)


def make_confirm(console: Console):
    def confirm(title: str, detail: str) -> str:
        console.print(f"\n[bold yellow]需要確認:{title}[/]")
        show_detail(console, detail)
        try:
            return input("允許? [y/n/always] ").strip().lower() or "n"
        except EOFError:
            return "n"
    return confirm


def _prompt_session() -> PromptSession:
    home_dir().mkdir(parents=True, exist_ok=True)
    kb = KeyBindings()

    @kb.add("enter")
    def _(event):
        buf = event.current_buffer
        if buf.text.endswith("\\"):
            buf.delete_before_cursor(1)
            buf.insert_text("\n")
        else:
            buf.validate_and_handle()

    @kb.add("escape", "enter")
    def _(event):
        event.current_buffer.insert_text("\n")

    return PromptSession(history=FileHistory(str(home_dir() / "history")), multiline=True,
                         key_bindings=kb, prompt_continuation="… ")


def git_command(agent: Agent, console: Console, cmd: str, arg: str) -> None:
    git = Git(agent.ctx.root, agent.cfg)

    def show(text: str) -> None:
        console.print(visible(text), markup=False, highlight=False)

    if cmd == "/git":
        if arg == "init":
            show(git.init())
            agent.tools.update(git_tools())
        else:
            show(format_status(git.status(), git.log(5)))
    elif cmd == "/diff":
        text = git.diff([arg] if arg else None)
        console.print(Syntax(visible(text), "diff", theme="ansi_dark") if text else "沒有變更。")
    elif cmd == "/branch":
        if arg:
            show(f"目前分支:{git.switch(arg)}")
            agent.ctx.indexer.submit() if agent.ctx.index.exists() else None
        else:
            current = git.status()["branch"]
            show("\n".join(("* " if b == current else "  ") + b for b in git.branches()) or current)
    elif cmd == "/commit":
        paths = [f["path"] for f in git.status()["files"] if not f["sensitive"]]
        if not paths:
            raise GitError("沒有可提交的變更")
        message = arg or git.suggest_message(agent.client, paths)
        show(git.describe_commit(paths, message))
        answer = input("提交? [y / n / 直接輸入新訊息] ").strip()
        if answer.lower() in ("", "n", "no"):
            show("已取消。")
            return
        show("已提交 " + git.commit(paths, message if answer.lower() in ("y", "yes") else answer))
    elif cmd == "/push":
        st, (_, url) = git.status(), git.remote()
        if input(f"推送分支 {st['branch']} 到 {url}? [y/N] ").strip().lower() == "y":
            show(git.push())
            if link := git.compare_url():
                show(f"建立 PR:{link}")


def handle_result(res: TurnResult, console: Console) -> None:
    if res.status == "error":
        hint = ("context 可能已超過上限:/compact 或 /clear。" if "context" in res.text.lower()
                else "請確認 llama-server / vLLM 已啟動(localcode doctor)。")
        console.print(f"錯誤:{res.text}", style="red", markup=False)
        console.print(hint, style="dim")
    elif res.status == "interrupted":
        console.print("\n[yellow]已中斷[/]")
    elif res.status in STATUS_MSG:
        console.print(f"\n[red]{res.text}[/]")


def run_repl(agent: Agent, cfg: Config, console: Console,
             new_session=lambda: None) -> int:
    ps = _prompt_session()
    console.print("[bold]localcode[/] — /help 查看指令,/exit 離開")
    while True:
        try:
            text = ps.prompt(f"[{agent.perms.mode}] > ").strip()
        except KeyboardInterrupt:
            console.print("[dim](Ctrl+C) 輸入 /exit 或按 Ctrl+D 離開[/]")
            continue
        except EOFError:
            return 0
        if not text:
            continue
        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            if cmd in ("/exit", "/quit"):
                return 0
            elif cmd == "/help":
                console.print(HELP, markup=False)
            elif cmd == "/clear":
                agent.reset(new_session())
                console.print("已清除對話。")
            elif cmd == "/mode":
                if arg.strip() in ("ask", "auto-edit", "plan"):
                    agent.perms.mode = arg.strip()
                console.print(f"mode: {agent.perms.mode}")
            elif cmd in ("/git", "/diff", "/commit", "/branch", "/push"):
                try:
                    git_command(agent, console, cmd, arg.strip())
                except (GitError, LLMError) as e:
                    console.print(str(e), style="red", markup=False)
                except (KeyboardInterrupt, EOFError):
                    console.print("已取消。")
            elif cmd == "/index":
                idx, worker = agent.ctx.index, agent.ctx.indexer
                if arg.strip() == "status":
                    console.print(idx.status() + (",更新中" if worker.busy() else "")
                                  + (f";上次:{worker.message}" if worker.message else ""),
                                  markup=False)
                else:
                    worker.submit(rebuild=arg.strip() == "rebuild")
                    console.print("已在背景開始索引,/index status 查看進度。")
            elif cmd == "/net":
                if arg.strip() in ("off", "ask", "allowlist"):
                    agent.set_net_mode(arg.strip())
                net = agent.ctx.net
                console.print(f"net: {net.mode}" + (",context 含網頁內容(寫入/指令需確認,/clear 解除)"
                                                    if net.tainted else ""))
            elif cmd == "/tokens":
                est = agent.token_estimate()
                used = agent.last_usage.get("prompt_tokens")
                console.print(f"估計 {est} tokens / {cfg.context_tokens}"
                              + (f"(伺服器回報 prompt_tokens={used})" if used else ""))
            elif cmd == "/model":
                from .hw import detect
                from .models import ModelError, ModelManager
                mgr = ModelManager(cfg, say=lambda t: console.print(t, markup=False))
                try:
                    if arg.strip():
                        console.print(mgr.use(arg.strip(), hw=detect(mgr.dir)), markup=False)
                    else:
                        console.print(f"使用中:{mgr.state() or '(未設定)'};已安裝:"
                                      f"{', '.join(mgr.registry()) or '(無)'}", markup=False)
                except ModelError as e:
                    console.print(f"[red]{e}[/]")
            elif cmd == "/compact":
                try:
                    console.print(agent.compact())
                except Exception as e:
                    console.print(f"[red]壓縮失敗:{e}[/]")
            else:
                console.print(f"未知指令 {cmd},輸入 /help")
            continue
        res = agent.run_turn(text)
        console.print()
        handle_result(res, console)
