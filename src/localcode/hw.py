"""Hardware detection (best effort; env vars override; callers fall back to manual input).

GPUs: NVIDIA through nvidia-smi, AMD (and driverless NVIDIA cards) through sysfs. On hybrid
machines the discrete NVIDIA card wins, then a discrete AMD card, then AMD integrated graphics.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

GB = 1024**3
VENDORS = {"0x10de": "nvidia", "0x1002": "amd", "0x8086": "intel"}
_AMD_DISCRETE = re.compile(r"\bRX\b|Navi|Polaris|Radeon Pro W|FirePro", re.I)


@dataclass
class GPU:
    vendor: str  # nvidia | amd | intel
    name: str
    vram_gb: float = 0.0  # dedicated memory
    shared_gb: float = 0.0  # system memory the driver may also use (integrated graphics)
    integrated: bool = False
    driver: bool = True  # a working driver was found


@dataclass
class HW:
    kind: str = "cpu"  # accelerator to use: nvidia | amd | apple | cpu
    vram_gb: float = 0.0  # memory usable for the model on that accelerator
    ram_gb: float = 0.0
    disk_gb: float = 0.0
    name: str = ""
    missing: list[str] = field(default_factory=list)  # fields the caller should ask the user for
    shared: bool = False  # vram_gb is shared with system RAM (AMD integrated graphics)
    gpus: list[GPU] = field(default_factory=list)
    cpu: str = ""
    wsl: bool = False
    notes: list[str] = field(default_factory=list)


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


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def _pci_name(run: Callable, slot: str, fallback: str) -> str:
    out = run(["lspci", "-s", slot]) if slot else None
    text = (out or "").strip().splitlines()[0] if (out or "").strip() else ""
    text = re.sub(r"\s*\(rev \w+\)\s*$", "", text.partition(": ")[2])
    model = re.findall(r"\[([^\]]+)\]", text)
    if model and model[-1] != "AMD/ATI":
        return model[-1].split("/")[0].strip()
    text = re.sub(r"^.*\[AMD/ATI\]\s*|^(NVIDIA|Intel) Corporation\s*", "", text).strip()
    return text or fallback


def _nvidia(run: Callable) -> list[GPU]:
    out = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus = []
    for ln in (out or "").strip().splitlines():
        name, _, mem = ln.rpartition(",")
        try:
            gpus.append(GPU("nvidia", name.strip(), float(mem) / 1024))
        except ValueError:
            continue
    return gpus


def _sysfs_gpus(sysfs: Path, run: Callable) -> list[GPU]:
    gpus = []
    try:
        cards = sorted(p for p in sysfs.iterdir() if re.fullmatch(r"card\d+", p.name))
    except OSError:
        return []
    for card in cards:
        dev = card / "device"
        vendor = VENDORS.get(_read(dev / "vendor").lower())
        if not vendor:
            continue
        uevent = dict(ln.split("=", 1) for ln in _read(dev / "uevent").splitlines() if "=" in ln)
        slot = uevent.get("PCI_SLOT_NAME", "")
        label = {"amd": "AMD Radeon", "nvidia": "NVIDIA GPU", "intel": "Intel Graphics"}[vendor]
        name = _pci_name(run, slot, f"({uevent.get('PCI_ID', '?')})")
        name = name if name.lower().startswith(label.split()[0].lower()) else f"{label.split()[0]} {name}"
        gpu = GPU(vendor, name, integrated=vendor == "intel", driver=vendor != "nvidia")
        if vendor == "amd":
            vram = _read(dev / "mem_info_vram_total")
            gpu.driver = vram.isdigit()  # only the amdgpu driver exposes this file
            gpu.vram_gb = int(vram) / GB if gpu.driver else 0.0
            gtt = _read(dev / "mem_info_gtt_total")
            gpu.shared_gb = int(gtt) / GB if gtt.isdigit() else 0.0
            gpu.integrated = gpu.driver and gpu.vram_gb < 3 and not _AMD_DISCRETE.search(name)
        gpus.append(gpu)
    return gpus


def _pick(hw: HW) -> None:
    """Choose the accelerator: NVIDIA, then discrete AMD, then AMD integrated graphics."""
    nv = [g for g in hw.gpus if g.vendor == "nvidia" and g.driver]
    amd = [g for g in hw.gpus if g.vendor == "amd" and g.driver]
    discrete = sorted((g for g in amd if not g.integrated), key=lambda g: -g.vram_gb)
    if nv:
        hw.kind, hw.vram_gb = "nvidia", sum(g.vram_gb for g in nv)
        hw.name = nv[0].name + (f" x{len(nv)}" if len(nv) > 1 else "")
    elif discrete:
        hw.kind, hw.vram_gb, hw.name = "amd", discrete[0].vram_gb, discrete[0].name
    elif amd:
        g = amd[0]
        hw.kind, hw.shared, hw.name = "amd", True, g.name
        hw.vram_gb = g.vram_gb + min(g.shared_gb, hw.ram_gb * 0.5)
    if any(g.vendor == "nvidia" and not g.driver for g in hw.gpus) and not nv:
        hw.notes.append("偵測到 NVIDIA 顯示卡但驅動未安裝(nvidia-smi 無法執行);安裝驅動後重新執行。")
    if any(g.vendor == "amd" and not g.driver for g in hw.gpus):
        hw.notes.append("偵測到 AMD 顯示卡但 amdgpu 核心驅動未載入;請更新核心 / linux-firmware。")


def detect(models_dir: Path, env=None, run: Callable = cmd_out, system: str | None = None,
           machine: str | None = None, sysfs: Path | None = None, proc: Path | None = None) -> HW:
    env = os.environ if env is None else env
    system, machine = system or platform.system(), machine or platform.machine()
    proc = proc or Path("/proc")
    hw = HW(ram_gb=_ram_gb(system, run))

    def override(var: str, attr: str) -> bool:
        try:
            setattr(hw, attr, float(env[var]) if env.get(var) else getattr(hw, attr))
        except ValueError:
            return False
        return bool(env.get(var))

    override("LOCALCODE_RAM_GB", "ram_gb")  # before choosing a GPU: shared memory depends on it
    probe = models_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        hw.disk_gb = shutil.disk_usage(probe).free / GB
    except OSError:
        pass
    override("LOCALCODE_DISK_GB", "disk_gb")
    if system == "Darwin":
        hw.cpu = (run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip()
        if machine == "arm64":
            hw.kind, hw.vram_gb, hw.name = "apple", hw.ram_gb, "Apple Silicon (unified memory)"
    else:
        m = re.search(r"^model name\s*:\s*(.+)$", _read(proc / "cpuinfo"), re.M)
        hw.cpu = m.group(1).strip() if m else ""
        hw.wsl = "microsoft" in _read(proc / "version").lower()
        seen = _sysfs_gpus(sysfs or Path("/sys/class/drm"), run)
        nv = _nvidia(run)
        hw.gpus = nv + [g for g in seen if not (g.vendor == "nvidia" and nv)]
        _pick(hw)
    if override("LOCALCODE_VRAM_GB", "vram_gb") and hw.kind == "cpu" and hw.vram_gb > 0:
        hw.kind = "nvidia"
    vendor = (env.get("LOCALCODE_GPU_VENDOR") or "").lower()
    if vendor in ("nvidia", "amd"):
        hw.kind, hw.shared = vendor, False
        hw.name = hw.name or f"{vendor.upper()} GPU(手動指定)"
    elif vendor in ("none", "cpu"):
        hw.kind, hw.vram_gb, hw.shared = "cpu", 0.0, False
    if hw.wsl and hw.kind == "cpu":
        hw.notes.append("WSL2 內只能使用 NVIDIA GPU。AMD 顯示卡請在 Windows 原生執行 Vulkan 版 "
                        "llama-server,並把 chat.base_url 指向它。")
    hw.missing = [a for a in ("ram_gb", "disk_gb") if getattr(hw, a) <= 0]
    return hw


def describe(hw: HW) -> str:
    accel = {"nvidia": f"NVIDIA {hw.name.removeprefix('NVIDIA ')}(VRAM {hw.vram_gb:.0f} GB)",
             "amd": f"{hw.name}(" + (f"內顯,與系統共用約 {hw.vram_gb:.0f} GB" if hw.shared
                                    else f"VRAM {hw.vram_gb:.0f} GB") + ")",
             "apple": hw.name, "cpu": "無可用 GPU"}[hw.kind]
    other = [g.name for g in hw.gpus if g.name not in hw.name and g.vendor != "intel"]
    lines = [f"加速裝置:{accel}" + (f";另有 {', '.join(other)}(不使用)" if other else "")]
    if hw.cpu:
        lines.append(f"CPU:{hw.cpu}")
    lines.append(f"RAM:{hw.ram_gb:.0f} GB   可用磁碟:{hw.disk_gb:.0f} GB" + ("   (WSL2)" if hw.wsl else ""))
    return "\n".join(lines)
