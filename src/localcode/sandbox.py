"""Command sandboxes: disposable Docker container (default) or guarded host execution."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
import selectors
import signal
import subprocess
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from .config import Config, SandboxCfg
from .paths import IGNORE_DIRS, SENSITIVE_DIRS, is_sensitive
from .tools import ToolError, truncate

# runner(argv, timeout=None, cwd=None, env=None) -> (returncode, merged output); raises TimeoutError
Runner = Callable[..., tuple[int, str]]

DOCKER_HINT = ("Docker is not available. Start Docker, or (at your own risk) set "
               "sandbox.mode = \"host\" in ~/.localcode/config.toml. Run `localcode doctor`.")


MAX_CAPTURE = 128 * 1024  # head and tail are kept; the middle of a flood is dropped


class _Capture:
    def __init__(self):
        self.head, self.tail, self.dropped = bytearray(), bytearray(), 0

    def add(self, data: bytes) -> None:
        room = MAX_CAPTURE - len(self.head)
        if room > 0:
            self.head += data[:room]
            data = data[room:]
        self.tail += data
        if len(self.tail) > MAX_CAPTURE:
            self.dropped += len(self.tail) - MAX_CAPTURE
            del self.tail[:-MAX_CAPTURE]

    def text(self) -> str:
        gap = f"\n... [{self.dropped} bytes dropped] ...\n".encode() if self.dropped else b""
        return bytes(self.head + gap + self.tail).decode(errors="replace")


def _kill_group(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def default_runner(argv, timeout=None, cwd=None, env=None,
                   cancelled: Callable[[], bool] | None = None) -> tuple[int, str]:
    try:
        p = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             start_new_session=True)
    except FileNotFoundError:
        return 127, f"{argv[0]}: command not found"
    deadline = time.monotonic() + timeout if timeout else float("inf")
    cap, exited = _Capture(), None
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(p.stdout, selectors.EVENT_READ)
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError(cap.text())
                if cancelled and cancelled():
                    raise KeyboardInterrupt
                if sel.select(0.05):
                    data = os.read(p.stdout.fileno(), 65536)
                    if not data:
                        break
                    cap.add(data)
                if p.poll() is not None:  # a background child may still hold the pipe
                    exited = exited or time.monotonic()
                    if time.monotonic() - exited > 0.5:
                        break
        try:
            left = None if deadline == float("inf") else max(0.0, deadline - time.monotonic())
            p.wait(timeout=left)
        except subprocess.TimeoutExpired:
            raise TimeoutError(cap.text()) from None
    finally:
        _kill_group(p)  # nothing outlives the command
        p.wait()
        p.stdout.close()
    return p.returncode, cap.text()


class Sandbox:
    def check(self, command: str) -> None: ...
    def run(self, command: str, timeout: int) -> str: raise NotImplementedError
    def close(self) -> None: ...


MAX_MASKS = 500


def secret_masks(root: Path) -> list[str]:
    """Mount arguments hiding sensitive files / dirs of the project from the container."""
    args: list[str] = []
    count = 0
    for d, dirs, files in os.walk(root):
        rel_dir = Path(d).relative_to(root)
        for name in [x for x in dirs if x in SENSITIVE_DIRS and not (Path(d) / x).is_symlink()]:
            args += ["--tmpfs", f"/workspace/{(rel_dir / name).as_posix()}:ro"]
            count += 1
        dirs[:] = [x for x in dirs if x not in IGNORE_DIRS and x not in SENSITIVE_DIRS]
        for name in files:
            rel = rel_dir / name
            if is_sensitive(rel) and not (Path(d) / name).is_symlink():
                buf = io.StringIO()
                csv.writer(buf, lineterminator="").writerow(
                    ["type=bind", "source=/dev/null", f"target=/workspace/{rel.as_posix()}",
                     "readonly"])
                args += ["--mount", buf.getvalue()]
                count += 1
        if count > MAX_MASKS:
            raise ToolError(f"more than {MAX_MASKS} sensitive files in the project; "
                            "refusing to start the sandbox (run from a narrower directory)")
    return args


def build_run_args(name: str, root: Path, sb: SandboxCfg, uid: int, gid: int) -> list[str]:
    """`docker run` argv for the long-lived, locked-down sandbox container."""
    if uid == 0:  # never run as root in the container, even when the host user is root
        uid = gid = 1000
    args = ["docker", "run", "-d", "--rm", "--init", "--name", name,
            "--user", f"{uid}:{gid}",
            "--cap-drop=ALL", "--security-opt", "no-new-privileges",
            "--network", "none",
            "--cpus", str(sb.cpus), "--memory", sb.memory, "--memory-swap", sb.memory,
            "--pids-limit", str(sb.pids),
            "--read-only", "--tmpfs", "/tmp:rw,exec,nosuid,size=512m",
            "-e", "HOME=/tmp", "-e", "TERM=dumb",
            # reading git state must work even if the mount's owner differs from the container uid
            "-e", "GIT_CONFIG_COUNT=1", "-e", "GIT_CONFIG_KEY_0=safe.directory",
            "-e", "GIT_CONFIG_VALUE_0=*",
            "-v", f"{root}:/workspace:rw", "-w", "/workspace"]
    # Keep git hooks / local config out of reach of code that runs in the container.
    for ro in (".git", ".localcode"):
        if (root / ro).exists():
            args += ["-v", f"{root / ro}:/workspace/{ro}:ro"]
    return [*args, *secret_masks(root), sb.image, "sleep", "86400"]  # self-destructs if we are killed


class DockerSandbox(Sandbox):
    def __init__(self, cfg: Config, root: Path, runner: Runner = default_runner):
        self.sb, self.root, self.runner = cfg.sandbox, Path(os.path.realpath(root)), runner
        tag = hashlib.sha1(str(self.root).encode()).hexdigest()[:8]
        self.name = f"localcode-{tag}-{uuid.uuid4().hex[:6]}"
        self.started = self.launched = False

    def available(self) -> bool:
        try:
            rc, _ = self.runner(["docker", "info", "--format", "{{.ServerVersion}}"], 15)
        except TimeoutError:
            return False
        return rc == 0

    def _alive(self) -> bool:
        try:
            rc, out = self.runner(["docker", "inspect", "-f", "{{.State.Running}}", self.name], 15)
        except TimeoutError:
            return False
        return rc == 0 and out.strip() == "true"

    def _ensure(self) -> None:
        if self.started and self._alive():
            return
        self.started = False
        if not self.available():
            raise ToolError(DOCKER_HINT)
        argv = build_run_args(self.name, self.root, self.sb, os.getuid(), os.getgid())
        self.launched = True  # from here on close() must clean up, even after a failure
        try:
            rc, out = self.runner(argv, 120)
        except TimeoutError:
            self.close()
            raise ToolError("starting the sandbox container timed out") from None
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
        except KeyboardInterrupt:
            self.close()  # killing the docker client alone leaves the command running inside
            raise
        return truncate(out) + f"\n[exit code {rc}]"

    def close(self) -> None:
        if self.launched:
            try:
                self.runner(["docker", "rm", "-f", self.name], 30)
            except (TimeoutError, OSError):
                pass
        self.started = self.launched = False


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


def make_sandbox(cfg: Config, root: Path, host_confirmed: bool = False,
                 runner: Runner = default_runner) -> Sandbox:
    if cfg.sandbox.mode == "host":
        return HostSandbox(root, host_confirmed, runner)
    return DockerSandbox(cfg, root, runner)
