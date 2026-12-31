import shutil

import pytest
from typer.testing import CliRunner

from localcode import cli, ops
from localcode.autoconf import format_plan, make_plan
from localcode.catalog import load_catalog
from localcode.config import Config
from localcode.hw import GB, HW, describe, detect
from localcode.models import judge

LSPCI = {
    "0000:03:00.0": "03:00.0 VGA compatible controller: Advanced Micro Devices, Inc. [AMD/ATI] "
                    "Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M] (rev c8)",
    "0000:c5:00.0": "c5:00.0 Display controller: Advanced Micro Devices, Inc. [AMD/ATI] "
                    "Rembrandt [Radeon 680M] (rev c8)",
    "0000:01:00.0": "01:00.0 VGA compatible controller: NVIDIA Corporation AD107M "
                    "[GeForce RTX 4060 Max-Q / Mobile] (rev a1)",
}
SMI_4060 = "NVIDIA GeForce RTX 4060 Laptop GPU, 8188\n"


def card(sysfs, n, vendor, slot, vram=None, gtt=None):
    d = sysfs / f"card{n}" / "device"
    d.mkdir(parents=True)
    (sysfs / f"card{n}-DP-1").mkdir()  # connectors must be ignored
    (d / "vendor").write_text(vendor + "\n")
    (d / "uevent").write_text(f"DRIVER=x\nPCI_ID=1002:744C\nPCI_SLOT_NAME={slot}\n")
    if vram is not None:
        (d / "mem_info_vram_total").write_text(str(int(vram * GB)))
        (d / "mem_info_gtt_total").write_text(str(int(gtt * GB)))


def run_for(smi=None):
    def run(argv):
        if argv[0] == "nvidia-smi":
            return smi
        if argv[0] == "lspci":
            return LSPCI.get(argv[-1])
        return None
    return run


def probe(tmp_path, smi=None, env=None, version="Linux version 6.8", ram=32):
    proc = tmp_path / "proc"
    proc.mkdir(exist_ok=True)
    (proc / "version").write_text(version)
    (proc / "cpuinfo").write_text("processor : 0\nmodel name\t: AMD Ryzen 7 7840HS\n")
    env = {"LOCALCODE_RAM_GB": str(ram), "LOCALCODE_DISK_GB": "200"} | (env or {})
    return detect(tmp_path, env, run_for(smi), "Linux", "x86_64", sysfs=tmp_path / "sys", proc=proc)


@pytest.fixture
def sysfs(tmp_path):
    (tmp_path / "sys").mkdir()
    return tmp_path / "sys"


def test_nvidia_only(tmp_path, sysfs):
    hw = probe(tmp_path, "NVIDIA GeForce RTX 4090, 24564\nNVIDIA GeForce RTX 4090, 24564\n")
    assert hw.kind == "nvidia" and 47 < hw.vram_gb < 49 and hw.name.endswith("x2")
    assert hw.cpu == "AMD Ryzen 7 7840HS" and not hw.shared


def test_hybrid_laptop_prefers_nvidia(tmp_path, sysfs):
    card(sysfs, 0, "0x1002", "0000:c5:00.0", vram=0.5, gtt=16)
    card(sysfs, 1, "0x10de", "0000:01:00.0")
    hw = probe(tmp_path, SMI_4060)
    assert hw.kind == "nvidia" and 7.9 < hw.vram_gb < 8.1 and not hw.shared
    assert [g.vendor for g in hw.gpus] == ["nvidia", "amd"] and hw.gpus[1].integrated
    assert "Radeon 680M" in describe(hw) and "不使用" in describe(hw)


def test_amd_discrete(tmp_path, sysfs):
    card(sysfs, 0, "0x1002", "0000:03:00.0", vram=20, gtt=31)
    hw = probe(tmp_path)
    assert hw.kind == "amd" and hw.vram_gb == 20 and not hw.shared
    assert hw.name == "AMD Radeon RX 7900 XT" and "VRAM 20 GB" in describe(hw)


def test_amd_integrated_shares_memory(tmp_path, sysfs):
    card(sysfs, 0, "0x1002", "0000:c5:00.0", vram=0.5, gtt=24)
    hw = probe(tmp_path, ram=32)
    assert hw.kind == "amd" and hw.shared and hw.vram_gb == 16.5  # VRAM + GTT capped at RAM/2
    assert "內顯" in describe(hw)


def test_amd_discrete_beats_integrated(tmp_path, sysfs):
    card(sysfs, 0, "0x1002", "0000:c5:00.0", vram=0.5, gtt=16)
    card(sysfs, 1, "0x1002", "0000:03:00.0", vram=20, gtt=31)
    hw = probe(tmp_path)
    assert hw.kind == "amd" and hw.vram_gb == 20 and not hw.shared


def test_drivers_missing(tmp_path, sysfs):
    card(sysfs, 0, "0x10de", "0000:01:00.0")
    card(sysfs, 1, "0x1002", "0000:03:00.0")  # no mem_info files: amdgpu not loaded
    hw = probe(tmp_path)
    assert hw.kind == "cpu" and len(hw.notes) == 2 and "NVIDIA" in hw.notes[0]
    status = {c.name: c.status for c in ops.check_gpu(Config(), lambda *a, **k: (0, ""), hw)}
    assert status["NVIDIA 驅動"] == "fail" and status["AMD 驅動"] == "fail"


def test_wsl_and_overrides(tmp_path, sysfs):
    hw = probe(tmp_path, version="Linux version 5.15 microsoft-standard-WSL2")
    assert hw.wsl and hw.kind == "cpu" and "Windows" in hw.notes[0]
    forced = probe(tmp_path, env={"LOCALCODE_GPU_VENDOR": "amd", "LOCALCODE_VRAM_GB": "16"})
    assert forced.kind == "amd" and forced.vram_gb == 16
    card(sysfs, 0, "0x1002", "0000:03:00.0", vram=20, gtt=31)
    assert probe(tmp_path, env={"LOCALCODE_GPU_VENDOR": "none"}).kind == "cpu"


# ---- recommendations ---------------------------------------------------------------------
def plan_for(**kw):
    return make_plan(HW(ram_gb=kw.pop("ram", 32), disk_gb=200, **kw), load_catalog())


@pytest.mark.parametrize("hw,accel,model,quant,ctx,chat_ngl,embed_ngl", [
    (dict(kind="nvidia", vram_gb=24), "cuda", "qwen2.5-coder-14b", "Q4_K_M", 32768, 99, 99),
    (dict(kind="nvidia", vram_gb=8), "cuda", "qwen2.5-coder-7b", "Q4_K_M", 16384, 99, 0),
    (dict(kind="nvidia", vram_gb=48, ram=64), "cuda", "qwen2.5-coder-32b", "Q4_K_M", 32768, 99, 99),
    (dict(kind="amd", vram_gb=16), "vulkan", "qwen2.5-coder-14b", "Q4_K_M", 16384, 99, 0),
    (dict(kind="amd", vram_gb=16.5, shared=True), "vulkan", "qwen2.5-coder-7b", "Q8_0", 16384, 99, 0),
    (dict(kind="apple", vram_gb=32), "host", "qwen2.5-coder-14b", "Q4_K_M", 32768, 99, 0),
    (dict(kind="cpu", ram=16), "cpu", "qwen2.5-coder-7b", "Q4_K_M", 16384, 0, 0),
])
def test_plans(hw, accel, model, quant, ctx, chat_ngl, embed_ngl):
    p = plan_for(**hw)
    got = (p.accel, p.chat.entry.id, p.chat.quant, p.ctx, p.chat_ngl, p.embed_ngl)
    assert got == (accel, model, quant, ctx, chat_ngl, embed_ngl)
    assert p.embed.entry.role == "embedding" and model in p.host_command().lower()


def test_small_gpu_partial_offload_and_no_fit():
    p = plan_for(kind="nvidia", vram_gb=4, ram=32)
    assert p.chat.entry.id == "qwen2.5-coder-7b" and 0 < p.chat_ngl < p.chat.entry.layers
    assert any("速度慢" in n for n in p.notes)
    none = plan_for(kind="cpu", ram=4)
    assert none.chat is None and any("記憶體不足" in n for n in none.notes)
    assert "無合適選項" in format_plan(none)


def test_judge_amd(tmp_path):
    assert judge(HW("amd", 16, 32), 13, "llama.cpp")[0] == "ok"
    assert judge(HW("amd", 16, 32), 20, "llama.cpp")[0] == "tight"
    assert judge(HW("amd", 16, 32), 13, "vllm") == ("no", "vLLM 需要 NVIDIA GPU")
    assert judge(HW("amd", 8, 32, shared=True), 9, "llama.cpp")[0] == "tight"


# ---- applying ---------------------------------------------------------------------------------
def test_env_compose_and_legacy(tmp_path):
    a = plan_for(kind="amd", vram_gb=16).answers()
    env = ops.render_env(a)
    assert "LOCALCODE_ACCEL=vulkan" in env and "CHAT_NGL=99" in env and "EMBED_NGL=0" in env
    (tmp_path / ".env").write_text(env)
    assert ops.accel(tmp_path) == "vulkan"
    cmd = ops.compose_cmd(tmp_path, ["llamacpp"], ops.accel(tmp_path), "up")
    assert str(tmp_path / "compose.vulkan.yaml") in cmd and "compose.gpu.yaml" not in " ".join(cmd)
    (tmp_path / ".env").write_text("LOCALCODE_GPU=1\n")  # written by older versions
    assert ops.accel(tmp_path) == "cuda"
    (tmp_path / ".env").write_text("LOCALCODE_ACCEL=cpu\n")
    assert ops.accel(tmp_path) == "" and "-f" in ops.compose_cmd(tmp_path, [], "", "up")
    assert plan_for(kind="apple", vram_gb=32).answers()["accel"] == "cpu"


def test_vulkan_override_file():
    from pathlib import Path
    text = (Path(ops.__file__).resolve().parents[2] / "deploy" / "compose.vulkan.yaml").read_text()
    assert "server-vulkan" in text and "/dev/dri:/dev/dri" in text and "privileged" not in text


def test_doctor_gpu(tmp_path):
    cfg = Config(deploy_dir=str(tmp_path))
    nv = HW("nvidia", 8, 32, name="RTX 4060")
    st = lambda checks: {c.name: c.status for c in checks}  # noqa: E731
    assert st(ops.check_gpu(cfg, lambda *a, **k: (0, '{"Runtimes":{"runc":{}}}'), nv))[
        "NVIDIA Container Toolkit"] == "fail"
    assert st(ops.check_gpu(cfg, lambda *a, **k: (0, '{"Runtimes":{"nvidia":{}}}'), nv))[
        "NVIDIA Container Toolkit"] == "ok"
    amd = HW("amd", 16, 32, name="AMD Radeon RX 7800 XT")
    assert st(ops.check_gpu(cfg, None, amd, tmp_path))["GPU"] == "fail"
    (tmp_path / "dri").mkdir()
    (tmp_path / "dri" / "renderD128").write_text("")
    assert st(ops.check_gpu(cfg, None, amd, tmp_path))["GPU"] == "ok"
    (tmp_path / ".env").write_text("LOCALCODE_ACCEL=cuda\n")
    res = ops.check_gpu(cfg, None, amd, tmp_path)
    assert st(res)["GPU 設定"] == "warn" and "vulkan" in res[-1].detail
    assert st(ops.check_gpu(cfg, None, HW("cpu", 0, 16)))["GPU"] == "warn"


def test_init_yes_writes_detected_setup(tmp_path, monkeypatch):
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    monkeypatch.setattr(ops, "deploy_dir", lambda cfg: deploy)
    for k, v in {"LOCALCODE_GPU_VENDOR": "amd", "LOCALCODE_VRAM_GB": "16", "LOCALCODE_RAM_GB": "32",
                 "LOCALCODE_DISK_GB": "200"}.items():
        monkeypatch.setenv(k, v)
    r = CliRunner().invoke(cli.app, ["init", "--yes"])
    assert r.exit_code == 0, r.output
    assert "Vulkan" in r.output and "qwen2.5-coder-14b" in r.output and "model pull" in r.output
    env = ops.read_env(deploy / ".env")
    assert env["LOCALCODE_ACCEL"] == "vulkan" and env["CHAT_CTX"] == "16384"
    home = tmp_path / "home" / "config.toml"
    assert "context_tokens = 16384" in home.read_text()
    shown = CliRunner().invoke(cli.app, ["hw"])
    assert shown.exit_code == 0 and "llama-server -hf" in shown.output
    assert shutil.which("git")
