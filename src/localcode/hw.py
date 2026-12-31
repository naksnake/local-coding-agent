"""Hardware detection (best effort; env vars override; callers fall back to manual input)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

GB = 1024**3


@dataclass
class HW:
    kind: str = "cpu"  # nvidia | apple | cpu
    vram_gb: float = 0.0  # GPU memory (apple: unified memory)
    ram_gb: float = 0.0
    disk_gb: float = 0.0
    name: str = ""
    missing: list[str] = field(default_factory=list)  # fields the caller should ask the user for


def cmd_out(argv: list[str]) -> str | None:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def _ram_gb(system: str, run: Callable) -> float:
    if system == "Darwin":
        out = run(["sysctl", "-n", "hw.memsize"])
        return int(out) / GB if out and out.strip().isdigit() else 0.0
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB
    except (ValueError, OSError, AttributeError):
        return 0.0


def detect(models_dir: Path, env=None, run: Callable = cmd_out, system: str | None = None,
           machine: str | None = None) -> HW:
    env = os.environ if env is None else env
    system, machine = system or platform.system(), machine or platform.machine()
    hw = HW(ram_gb=_ram_gb(system, run))
    probe = models_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        hw.disk_gb = shutil.disk_usage(probe).free / GB
    except OSError:
        pass
    if system == "Darwin" and machine == "arm64":
        hw.kind, hw.vram_gb, hw.name = "apple", hw.ram_gb, "Apple Silicon (unified memory)"
    elif shutil.which("nvidia-smi") or run is not cmd_out:
        out = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        rows = [ln.split(",") for ln in (out or "").strip().splitlines() if "," in ln]
        if rows:
            try:
                hw.kind = "nvidia"
                hw.vram_gb = sum(float(r[1]) for r in rows) / 1024
                hw.name = rows[0][0].strip() + (f" x{len(rows)}" if len(rows) > 1 else "")
            except ValueError:
                hw.kind = "cpu"
    for var, attr in (("LOCALCODE_VRAM_GB", "vram_gb"), ("LOCALCODE_RAM_GB", "ram_gb"),
                      ("LOCALCODE_DISK_GB", "disk_gb")):
        try:
            if env.get(var):
                setattr(hw, attr, float(env[var]))
                if attr == "vram_gb" and hw.kind == "cpu" and hw.vram_gb > 0:
                    hw.kind = "nvidia"
        except ValueError:
            pass
    hw.missing = [a for a in ("ram_gb", "disk_gb") if getattr(hw, a) <= 0]
    return hw
