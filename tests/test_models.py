import hashlib
import json

import httpx
import pytest
from conftest import FakeClient
from fakehf import FakeHF

from localcode import ops
from localcode.catalog import Entry, Quant, load_catalog
from localcode.config import Config, home_dir
from localcode.download import (
    Downloader,
    DownloadError,
    Policy,
    check_format,
    dest_in,
    hf_token,
    safe_relpath,
)
from localcode.hw import HW, detect
from localcode.llm import ChatResponse, LLMError
from localcode.models import ModelError, ModelManager, recommend
from localcode.parsing import ToolCall
from localcode.tools import default_tools

DATA = b"GGUF" + bytes(range(200)) * 50


def entry(id="m1", role="chat", repo="acme/m1-GGUF", files=("m1.gguf",), sha=None, **kw):
    q = Quant(files=list(files), size_gb=0.00001, sha256=sha or {})
    return Entry(id=id, role=role, hf_repo=repo, vllm_repo=kw.pop("vllm_repo", "acme/m1"),
                 params_b=1, layers=2, kv_heads=2, head_dim=8, tool_calling=kw.pop("tc", True),
                 vllm_tool_parser="hermes", quants={"Q4": q}, **kw)


@pytest.fixture
def env(tmp_path):
    d = tmp_path / "deploy"
    d.mkdir()
    (d / ".env").write_text("LOCALCODE_GPU=0\n")
    return d, tmp_path / "models"


def mgr(env, hf=None, backend="llama.cpp", catalog=None, runner=None, client=None, **kw):
    d, models = env
    cfg = Config(backend=backend, deploy_dir=str(d), models={"dir": str(models)})
    return ModelManager(cfg, runner=runner or (lambda a, t=None, **k: (0, "")),
                        client_factory=lambda c: client or FakeClient([]),
                        transport=hf.transport() if hf else None,
                        catalog=catalog or {"m1": entry()}, **kw)


# ---- download policy -------------------------------------------------------------
@pytest.mark.parametrize("url", [
    "https://huggingface.co/a/b/resolve/main/x.gguf", "https://cdn-lfs.hf.co/x",
    "https://cas-bridge.xethub.hf.co/x", "https://cdn-lfs-us-1.huggingface.co/x"])
def test_policy_allows_hf(url):
    Policy("https://huggingface.co").check_url(url)


@pytest.mark.parametrize("url", [
    "https://evilhuggingface.co/x", "https://huggingface.co.evil.com/x", "https://evil.com/x",
    "http://huggingface.co/x", "https://user:pw@huggingface.co/x", "https://huggingface.co:8443/x",
    "https://1.2.3.4/x", "ftp://huggingface.co/x", "https://huggingface.co@evil.com/x",
    "file:///etc/passwd"])
def test_policy_rejects(url):
    with pytest.raises(DownloadError):
        Policy("https://huggingface.co").check_url(url)


def test_policy_mirror_and_local_fake():
    p = Policy("https://hf-mirror.example.org", ["cdn.mirror.example.org"])
    p.check_url("https://hf-mirror.example.org/a")
    p.check_url("https://cdn.mirror.example.org/a")
    with pytest.raises(DownloadError):
        p.check_url("https://other.example.org/a")
    Policy("http://127.0.0.1:9000").check_url("http://127.0.0.1:9000/x")  # configured loopback
    with pytest.raises(DownloadError):
        Policy("https://huggingface.co").check_url("http://127.0.0.1:9000/x")


def test_redirect_to_evil_host_blocked(env):
    hf = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}, cdn_redirect="https://evil.example.com/x")
    with pytest.raises(ModelError, match="host not allowed"):
        mgr(env, hf).pull("m1")
    assert "evil.example.com" not in hf.hosts()  # never even contacted
    assert not list(env[1].rglob("*.gguf*"))


def test_redirect_downgrade_and_loop_blocked(env):
    hf = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}, cdn_redirect="http://cdn-lfs.hf.co/x")
    with pytest.raises(ModelError, match="scheme"):
        mgr(env, hf).pull("m1")
    hf2 = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}, cdn_redirect="https://cdn-lfs.hf.co/x")
    with pytest.raises(ModelError, match="redirects"):
        mgr(env, hf2).pull("m1")


def test_token_only_to_primary_host(env, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    hf = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}})
    mgr(env, hf).pull("m1")
    by_host = {r.url.host: r.headers.get("authorization") for r in hf.requests}
    assert by_host["huggingface.co"] == "Bearer hf_secret" and by_host["cdn-lfs.hf.co"] is None
    monkeypatch.delenv("HF_TOKEN")
    assert hf_token() is None


@pytest.mark.parametrize("name", ["../x.gguf", "a/../../x", "/etc/passwd", "a\\b.gguf", ".hidden",
                                  "a//b", "x\x00.gguf", "", "a b.gguf", "..", "a/./b"])
def test_unsafe_filenames(name, tmp_path):
    with pytest.raises(DownloadError):
        safe_relpath(name)


def test_dest_in_stays_inside(tmp_path):
    assert dest_in(tmp_path, "sub/ok.gguf").is_relative_to(tmp_path.resolve())
    (tmp_path / "link").symlink_to("/tmp")
    with pytest.raises(DownloadError):
        dest_in(tmp_path, "link/x.gguf")


def test_format_policy():
    assert check_format("a.gguf", "llama.cpp") is None
    for bad in ("a.safetensors", "a.bin", "a.pkl", "a.py"):
        assert check_format(bad, "llama.cpp", True)  # llama.cpp: .gguf only, even with the flag
    assert check_format("m.safetensors", "vllm") is None and check_format("config.json", "vllm") is None
    for bad in ("m.bin", "m.pt", "m.pth", "m.pkl", "m.ckpt"):
        assert "unsafe" in check_format(bad, "vllm")
        assert check_format(bad, "vllm", True).startswith("warn:")
    assert "remote code" in check_format("modeling.py", "vllm", True)
    assert check_format("a.exe", "vllm")


def test_catalog_with_bad_names_or_formats_rejected(env):
    for files in (["../evil.gguf"], ["m.bin"], ["m.safetensors"]):
        m = mgr(env, FakeHF({}), catalog={"m1": entry(files=files)})
        with pytest.raises(ModelError):
            m.pull("m1")


# ---- pull / resume / sha / disk ----------------------------------------------------
def test_pull_ok_registers_and_cleans_partial(env):
    hf = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}})
    rec = mgr(env, hf).pull("m1")
    f = env[1] / "m1-Q4" / "m1.gguf"
    assert f.read_bytes() == DATA and not f.with_name("m1.gguf.partial").exists()
    assert rec["main_file"] == "m1.gguf" and mgr(env).registry()["m1"]["quant"] == "Q4"


def test_sharded_gguf(env):
    names = ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"]
    hf = FakeHF({"acme/m1-GGUF": {n: DATA + n.encode() for n in names}})
    rec = mgr(env, hf, catalog={"m1": entry(files=names)}).pull("m1")
    assert rec["main_file"] == names[0] and all((env[1] / "m1-Q4" / n).exists() for n in names)


def test_resume_with_range(tmp_path):
    hf = FakeHF({"o/r": {"f.gguf": DATA}}, flaky=1)
    dl = Downloader(Policy("https://huggingface.co"), hf.transport())
    url, dest = "https://huggingface.co/o/r/resolve/main/f.gguf", tmp_path / "f.gguf"
    with pytest.raises(DownloadError, match="resume"):
        dl.download_file(url, dest, attempts=1)
    part = tmp_path / "f.gguf.partial"
    assert part.exists() and 0 < part.stat().st_size < len(DATA) and not dest.exists()
    dl.download_file(url, dest, attempts=1)
    assert dest.read_bytes() == DATA and not part.exists()
    ranged = [r.headers.get("range") for r in hf.requests if r.url.host == "cdn-lfs.hf.co"]
    assert ranged[0] is None and ranged[-1] == f"bytes={len(DATA) // 2}-"


def test_automatic_retry_resumes(tmp_path):
    hf = FakeHF({"o/r": {"f.gguf": DATA}}, flaky=1)
    dl = Downloader(Policy("https://huggingface.co"), hf.transport())
    dl.download_file("https://huggingface.co/o/r/resolve/main/f.gguf", tmp_path / "f.gguf")
    assert (tmp_path / "f.gguf").read_bytes() == DATA


def test_complete_partial_416(tmp_path):
    hf = FakeHF({"o/r": {"f.gguf": DATA}})
    (tmp_path / "f.gguf.partial").write_bytes(DATA)
    Downloader(Policy("https://huggingface.co"), hf.transport()).download_file(
        "https://huggingface.co/o/r/resolve/main/f.gguf", tmp_path / "f.gguf")
    assert (tmp_path / "f.gguf").read_bytes() == DATA


def test_sha_mismatch_never_renamed(env):
    hf = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}, corrupt=True)
    with pytest.raises(ModelError, match="SHA256 mismatch"):
        mgr(env, hf).pull("m1")
    d = env[1] / "m1-Q4"
    assert not (d / "m1.gguf").exists() and not (d / "m1.gguf.partial").exists()
    assert "m1" not in mgr(env).registry()


def test_catalog_sha_overrides_and_mismatch(env):
    hf = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}})
    bad = {"m1": entry(sha={"m1.gguf": "0" * 64})}
    with pytest.raises(ModelError, match="mismatch"):
        mgr(env, hf, catalog=bad).pull("m1")
    good = {"m1": entry(sha={"m1.gguf": hashlib.sha256(DATA).hexdigest()})}
    mgr(env, hf, catalog=good).pull("m1")


def test_disk_space_checked_before_download(env, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10, 9, 1))
    hf = FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}})
    with pytest.raises(ModelError, match="disk space"):
        mgr(env, hf).pull("m1")
    assert not any(r.url.host == "cdn-lfs.hf.co" for r in hf.requests)


def vllm_repo(**extra):
    files = {"model-00001.safetensors": DATA, "config.json": b"{}", "tokenizer.json": b"{}",
             "pytorch_model.bin": b"pickle", "modeling_x.py": b"import os", "README.md": b"hi"}
    return FakeHF({"acme/m1": files | extra})


def test_vllm_pull_only_safe_files(env):
    hf = vllm_repo()
    rec = mgr(env, hf, backend="vllm").pull("m1")
    got = {p.name for p in (env[1] / "m1").iterdir()}
    assert got == {"model-00001.safetensors", "config.json", "tokenizer.json"}
    assert rec["format"] == "safetensors" and rec["parser"] == "hermes"


def test_vllm_unsafe_requires_flag_and_warns(env):
    hf = FakeHF({"acme/m1": {"pytorch_model.bin": b"pickle!", "config.json": b"{}"}})
    with pytest.raises(ModelError, match="--allow-unsafe-format"):
        mgr(env, hf, backend="vllm").pull("m1")
    said = []
    m = mgr(env, hf, backend="vllm", say=said.append)
    m.pull("m1", allow_unsafe=True)
    assert (env[1] / "m1" / "pytorch_model.bin").exists() and any("unsafe" in s for s in said)
    assert not any(p.suffix == ".py" for p in (env[1] / "m1").iterdir())


def test_vllm_skips_traversal_sibling(env):
    hf = vllm_repo(**{"../evil.safetensors": b"x"})
    mgr(env, hf, backend="vllm").pull("m1")
    assert not (env[1] / "evil.safetensors").exists()


# ---- use / rollback ------------------------------------------------------------------
def tool_client(ok=True):
    r = ChatResponse(tool_calls=[ToolCall("ping", '{"text": "ok"}')]) if ok else \
        ChatResponse(content="no tools")
    return FakeClient([r, r])


class Runner:
    def __init__(self, fail_calls=()):
        self.calls, self.fail = [], set(fail_calls)

    def __call__(self, argv, timeout=None, cwd=None, env=None):
        self.calls.append(argv)
        return (1, "unhealthy") if len(self.calls) in self.fail else (0, "")


def installed(env, **kw):
    m = mgr(env, FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}), **kw)
    m.pull("m1")
    return m


def test_use_success_restarts_only_target_service(env):
    r = Runner()
    m = installed(env, runner=r, client=tool_client())
    msg = m.use("m1", ctx=4096)
    assert "m1" in msg and m.state() == {"chat": "m1"}
    cmd = r.calls[0]
    assert cmd[-5:] == ["up", "-d", "--force-recreate", "--wait", "llamacpp-chat"]
    assert cmd.count("--profile") == 1 and "llamacpp" in cmd
    envs = ops.read_env(env[0] / ".env.models")
    assert envs["CHAT_MODEL_FILE"] == "m1-Q4/m1.gguf" and envs["CHAT_CTX"] == "4096"
    assert envs["MODELS_DIR"] == str(env[1])
    assert "compose.yaml" in " ".join(cmd) and (env[0] / "compose.yaml").exists() is False


def test_use_tool_calling_failure_rolls_back(env):
    (env[0] / ".env.models").write_text("CHAT_MODEL_FILE=old/old.gguf\n")
    before = (env[0] / ".env.models").read_text()
    r = Runner()
    m = installed(env, runner=r, client=tool_client(ok=False))
    with pytest.raises(ModelError, match="回滾"):
        m.use("m1")
    assert (env[0] / ".env.models").read_text() == before
    assert len(r.calls) == 2 and r.calls[0][-1] == r.calls[1][-1] == "llamacpp-chat"
    assert m.state() == {}


def test_use_healthcheck_failure_rolls_back_and_removes_new_override(env):
    r = Runner(fail_calls=[1])
    m = installed(env, runner=r, client=tool_client())
    with pytest.raises(ModelError, match="healthcheck"):
        m.use("m1")
    assert not (env[0] / ".env.models").exists() and len(r.calls) == 2 and m.state() == {}


def test_use_compat_checks(env):
    m = installed(env, runner=Runner(), client=tool_client())
    m.cfg = Config(backend="vllm", deploy_dir=str(env[0]), models={"dir": str(env[1])})
    with pytest.raises(ModelError, match="incompatible"):
        m.use("m1")
    m = mgr(env, FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}), catalog={"m1": entry(tc=False)})
    m.pull("m1")
    with pytest.raises(ModelError, match="tool calling"):
        m.use("m1")
    with pytest.raises(ModelError, match="not installed"):
        m.use("nope")


def test_use_refuses_model_that_does_not_fit(env):
    big = entry()
    big.quants["Q4"].size_gb = 500
    m = mgr(env, FakeHF({"acme/m1-GGUF": {"m1.gguf": DATA}}), catalog={"m1": big},
            runner=Runner(), client=tool_client())
    m.registry  # noqa: B018
    m._save(m.reg_path, {"m1": {"id": "m1", "role": "chat", "format": "gguf", "quant": "Q4",
                                "dir": "m1-Q4", "main_file": "m1.gguf", "tool_calling": True,
                                "context": 4096}})
    hw = HW("cpu", 0, 16, 100)
    with pytest.raises(ModelError, match="not fit"):
        m.use("m1", hw=hw)


def test_embedding_switch_warns_and_vllm_env(env):
    emb = entry("e1", "embedding", "acme/e1-GGUF", ("e1.gguf",), pooling="last")
    hf = FakeHF({"acme/e1-GGUF": {"e1.gguf": DATA}, "acme/m1": {"w.safetensors": DATA}})
    r = Runner()
    m = mgr(env, hf, catalog={"e1": emb, "e2": emb.model_copy(update={"id": "e2"}), "m1": entry()},
            runner=r, client=FakeClient([]))
    m.pull("e1")
    m.pull("e2")
    assert "重建" not in m.use("e1")
    out = m.use("e2")
    assert "重建" in out and r.calls[-1][-1] == "llamacpp-embed"
    assert ops.read_env(env[0] / ".env.models")["EMBED_POOLING"] == "last"
    # vLLM chat: parser + local path, never trust_remote_code
    v = mgr(env, hf, backend="vllm", runner=r, client=tool_client())
    v.pull("m1")
    v.use("m1")
    e = ops.read_env(env[0] / ".env.models")
    assert e["VLLM_MODEL"] == "/models/m1" and e["VLLM_TOOL_PARSER"] == "hermes"
    assert not any("trust" in k.lower() for k in e)


def test_embedding_health_failure_rolls_back(env):
    class Bad(FakeClient):
        def embed(self, texts):
            raise LLMError("no embeddings")

    emb = entry("e1", "embedding", "acme/e1-GGUF", ("e1.gguf",))
    m = mgr(env, FakeHF({"acme/e1-GGUF": {"e1.gguf": DATA}}), catalog={"e1": emb},
            runner=Runner(), client=Bad([]))
    m.pull("e1")
    with pytest.raises(ModelError):
        m.use("e1")


def test_rm_and_import(env, tmp_path):
    m = installed(env, runner=Runner(), client=tool_client())
    m.use("m1")
    with pytest.raises(ModelError, match="in use"):
        m.rm("m1")
    m.rm("m1", force=True)
    assert not (env[1] / "m1-Q4").exists() and m.registry() == {}
    src = tmp_path / "x.gguf"
    src.write_bytes(DATA)
    m.import_model(src, "mine")
    assert (env[1] / "mine" / "x.gguf").exists() and m.registry()["mine"]["main_file"] == "x.gguf"
    bad = tmp_path / "x.bin"
    bad.write_bytes(b"1")
    with pytest.raises(ModelError):
        m.import_model(bad, "bad")
    with pytest.raises(ModelError):
        m.import_model(tmp_path, "dir")  # llama.cpp needs a .gguf file


# ---- hardware / recommendation / catalog / tools -----------------------------------------
def test_recommend_verdicts():
    cat = load_catalog()
    by = lambda hw, be="llama.cpp": {r.entry.id: r for r in recommend(hw, cat, be)}  # noqa: E731
    big = by(HW("nvidia", 24, 64, 500))
    assert big["qwen2.5-coder-7b"].verdict == "ok" and big["qwen2.5-coder-32b"].verdict != "ok"
    assert big["qwen2.5-coder-7b"].quant == "Q8_0"  # best quant that still fits
    small = by(HW("cpu", 0, 8, 100))
    assert small["qwen2.5-coder-32b"].verdict == "no" and "超過 RAM" in small["qwen2.5-coder-32b"].reason
    assert small["qwen2.5-coder-7b"].verdict in ("tight", "no")
    assert by(HW("cpu", 0, 64, 100))["qwen2.5-coder-7b"].verdict == "tight"
    apple = by(HW("apple", 16, 16, 100))
    assert apple["qwen2.5-coder-7b"].verdict == "ok" and apple["qwen2.5-coder-32b"].verdict == "no"
    v = by(HW("apple", 64, 64, 100), "vllm")
    assert all(r.verdict == "no" and "NVIDIA" in r.reason for r in v.values())
    assert all(r.entry.role == "chat" for r in v.values())


def test_hw_detect_nvidia_apple_env_and_missing(tmp_path):
    smi = "NVIDIA RTX 4090, 24564\n"
    run = lambda argv: smi if argv[0] == "nvidia-smi" else None  # noqa: E731
    hw = detect(tmp_path, {}, run, "Linux", "x86_64", sysfs=tmp_path / "none")
    assert hw.kind == "nvidia" and 23 < hw.vram_gb < 25 and hw.disk_gb > 0
    mac = detect(tmp_path, {}, lambda a: str(32 * 1024**3) if a[0] == "sysctl" else None,
                 "Darwin", "arm64")
    assert mac.kind == "apple" and mac.vram_gb == mac.ram_gb == 32
    o = detect(tmp_path, {"LOCALCODE_VRAM_GB": "12", "LOCALCODE_RAM_GB": "48"}, lambda a: None,
               "Linux", "x86_64", sysfs=tmp_path / "none")
    assert o.kind == "nvidia" and o.vram_gb == 12 and o.ram_gb == 48
    none = detect(tmp_path, {}, lambda a: None, "Darwin", "x86_64")
    assert "ram_gb" in none.missing  # caller falls back to manual input


def test_catalog_builtin_and_user_override():
    cat = load_catalog()
    assert {"chat", "embedding"} == {e.role for e in cat.values()}
    assert sum(e.role == "embedding" for e in cat.values()) == 2 and all(
        e.tool_calling and e.vllm_tool_parser for e in cat.values() if e.role == "chat")
    (home_dir()).mkdir(parents=True, exist_ok=True)
    (home_dir() / "catalog.toml").write_text(
        '[[model]]\nid="qwen2.5-coder-7b"\nrole="chat"\nhf_repo="me/x"\nparams_b=1\nlayers=1\n'
        'kv_heads=1\nhead_dim=1\n')
    assert load_catalog()["qwen2.5-coder-7b"].hf_repo == "me/x"


def test_llm_has_no_download_or_model_tools():
    names = set(default_tools())
    assert not any(w in n for n in names for w in ("pull", "download", "model", "fetch", "install"))
    # and the agent module never imports the download / model code
    import localcode.agent as a
    import localcode.tools as t
    for mod in (a, t):
        assert "download" not in mod.__dict__ and "models" not in mod.__dict__
        src = open(mod.__file__).read()
        assert "from .download" not in src and "from .models" not in src


def test_compose_vllm_mounts_models_readonly():
    from pathlib import Path
    text = Path(ops.__file__).resolve().parents[2].joinpath("deploy/compose.yaml").read_text()
    assert ":/models:ro" in text.split("  vllm:")[1].split("  searxng:")[0]
    json.dumps({})  # keep json import used
    assert httpx  # noqa
