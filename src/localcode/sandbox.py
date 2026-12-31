"""Command sandboxes: disposable Docker container (default) or guarded host execution."""

from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path

from .config import Config, SandboxCfg
from .tools import ToolError, truncate

# runner(argv, timeout=None, cwd=None, env=None) -> (returncode, merged output); raises TimeoutError
Runner = Callable[..., tuple[int, str]]

DOCKER_HINT = ("Docker is not available. Start Docker, or (at your own risk) set "
               "sandbox.mode = \"host\" in ~/.localcode/config.toml. Run `localcode doctor`.")


def default_runner(argv, timeout=None, cwd=None, env=None) -> tuple[int, str]:
    try:
        p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", start_new_session=True)
    except FileNotFoundError:
        return 127, f"{argv[0]}: command not found"
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        raise TimeoutError(out or "") from None
    except KeyboardInterrupt:
        os.killpg(p.pid, signal.SIGKILL)
        raise
    return p.returncode, out or ""


class Sandbox:
    def check(self, command: str) -> None: ...
    def run(self, command: str, timeout: int) -> str: raise NotImplementedError
    def close(self) -> None: ...


def build_run_args(name: str, root: Path, sb: SandboxCfg, uid: int, gid: int) -> list[str]:
    """`docker run` argv for the long-lived, locked-down sandbox container."""
    args = ["docker", "run", "-d", "--rm", "--init", "--name", name,
            "--user", f"{uid}:{gid}",
            "--cap-drop=ALL", "--security-opt", "no-new-privileges",
            "--network", "none",
            "--cpus", str(sb.cpus), "--memory", sb.memory, "--memory-swap", sb.memory,
            "--pids-limit", str(sb.pids),
            "--read-only", "--tmpfs", "/tmp:rw,exec,nosuid,size=512m",
            "-e", "HOME=/tmp", "-e", "TERM=dumb",
            "-v", f"{root}:/workspace:rw", "-w", "/workspace"]
    # Keep git hooks / local config out of reach of code that runs in the container.
    for ro in (".git", ".localcode"):
        if (root / ro).exists():
            args += ["-v", f"{root / ro}:/workspace/{ro}:ro"]
    return [*args, sb.image, "sleep", "infinity"]


class DockerSandbox(Sandbox):
    def __init__(self, cfg: Config, root: Path, runner: Runner = default_runner):
        self.sb, self.root, self.runner = cfg.sandbox, Path(os.path.realpath(root)), runner
        tag = hashlib.sha1(str(self.root).encode()).hexdigest()[:8]
        self.name = f"localcode-{tag}-{uuid.uuid4().hex[:6]}"
        self.started = False

    def available(self) -> bool:
        rc, _ = self.runner(["docker", "info", "--format", "{{.ServerVersion}}"], 15)
        return rc == 0

    def _alive(self) -> bool:
        rc, out = self.runner(["docker", "inspect", "-f", "{{.State.Running}}", self.name], 15)
        return rc == 0 and out.strip() == "true"

    def _ensure(self) -> None:
        if self.started and self._alive():
            return
        self.started = False
        if not self.available():
            raise ToolError(DOCKER_HINT)
        argv = build_run_args(self.name, self.root, self.sb, os.getuid(), os.getgid())
        rc, out = self.runner(argv, 120)
        if rc != 0:
            raise ToolError(f"failed to start sandbox container: {out.strip()[:300]}\n"
                            f"Is the image built? docker build -t {self.sb.image} deploy/sandbox")
        self.started = True

    def run(self, command: str, timeout: int) -> str:
        self._ensure()
        argv = ["docker", "exec", "-w", "/workspace", self.name, "bash", "-c", command]
        try:
            rc, out = self.runner(argv, timeout)
        except TimeoutError as e:
            self.close()  # kills the runaway process; a fresh container starts on next call
            return truncate(str(e.args[0]) if e.args else "") + \
                f"\n[timed out after {timeout}s; sandbox container reset]"
        return truncate(out) + f"\n[exit code {rc}]"

    def close(self) -> None:
        if self.started or self.name:
            try:
                self.runner(["docker", "rm", "-f", self.name], 30)
            except (TimeoutError, OSError):
                pass
        self.started = False


DANGEROUS = [re.compile(p, re.I) for p in (
    r"\brm\s+-[a-z]*r[a-z]*\s+(-\S+\s+)*(/|~|\$HOME)(\s|$|\*)",
    r"\bmkfs\b", r"\bdd\b[^|;]*\bof=/dev/", r">\s*/dev/(sd|nvme|hd|vd)",
    r":\(\)\s*\{.*\};\s*:", r"\b(curl|wget)\b[^|;]*\|\s*(sudo\s+)?(ba|z)?sh\b",
    r"\bsudo\b", r"\bchmod\s+(-\S+\s+)*[0-7]*777\s+/(\s|$)", r"\b(shutdown|reboot|halt|poweroff)\b",
    r"\bgit\s+push\b[^;|&]*(--force|\s-f\b)",
)]
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL", re.I)


class HostSandbox(Sandbox):
    """Runs commands directly on the host. Needs explicit confirmation + a command denylist."""

    def __init__(self, root: Path, confirmed: bool = False, runner: Runner = default_runner):
        self.root, self.confirmed, self.runner = root, confirmed, runner

    def check(self, command: str) -> None:
        if not self.confirmed:
            raise ToolError("host execution mode was not confirmed by the user; bash is disabled")
        for rx in DANGEROUS:
            if rx.search(command):
                raise ToolError(f"command blocked by host-mode denylist ({rx.pattern[:40]}...)")

    def run(self, command: str, timeout: int) -> str:
        self.check(command)
        env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
        try:
            rc, out = self.runner(["bash", "-c", command], timeout, self.root, env)
        except TimeoutError as e:
            return truncate(str(e.args[0]) if e.args else "") + f"\n[timed out after {timeout}s]"
        return truncate(out) + f"\n[exit code {rc}]"


def make_sandbox(cfg: Config, root: Path, host_confirmed: bool = False) -> Sandbox:
    if cfg.sandbox.mode == "host":
        return HostSandbox(root, host_confirmed)
    return DockerSandbox(cfg, root)
