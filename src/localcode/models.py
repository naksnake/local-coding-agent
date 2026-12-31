"""Model management: registry, recommendations, pull / use (with rollback) / rm / import."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import ops
from .catalog import Entry, load_catalog
from .config import Config, home_dir
from .download import (
    Downloader,
    DownloadError,
    Policy,
    check_format,
    dest_in,
    hf_token,
    resolve_url,
    safe_relpath,
    sha256_file,
)
from .hw import HW
from .llm import LLMClient, OpenAICompatClient
from .sandbox import Runner, default_runner

GB = 1024**3
RANK = {"ok": 0, "tight": 1, "no": 2}
LABEL = {"ok": "放得下", "tight": "勉強", "no": "放不下"}


class ModelError(Exception):
    pass


# ---- recommendation ------------------------------------------------------------
@dataclass
class Rec:
    entry: Entry
    quant: str
    weights_gb: float
    kv_gb: float
    overhead_gb: float
    verdict: str
    reason: str

    @property
    def need_gb(self) -> float:
        return self.weights_gb + self.kv_gb + self.overhead_gb


def estimate(entry: Entry, quant: str, ctx: int, backend: str) -> tuple[float, float, float]:
    weights = entry.quants[quant].size_gb if backend == "llama.cpp" else entry.params_b * 2
    kv = 2 * entry.layers * entry.kv_heads * entry.head_dim * ctx * 2 / 1e9  # fp16 K+V
    return weights, kv, 1.0 + 0.05 * weights


def judge(hw: HW, need: float, backend: str) -> tuple[str, str]:
    n = f"需要約 {need:.1f} GB"
    if backend == "vllm" and hw.kind != "nvidia":
        return "no", "vLLM 需要 NVIDIA GPU"
    if hw.kind == "amd" and hw.shared:
        if need <= hw.vram_gb * 0.9:
            return "ok", f"{n},內顯可用的共用記憶體約 {hw.vram_gb:.0f} GB(速度有限)"
        if need <= hw.ram_gb * 0.7:
            return "tight", f"{n},超過內顯可用記憶體,部分改由 CPU 執行,速度慢"
        return "no", f"{n},超過 RAM {hw.ram_gb:.0f} GB"
    if hw.kind in ("nvidia", "amd") and hw.vram_gb > 0:
        budget = hw.vram_gb * 0.92
        if need <= budget:
            return "ok", f"{n},可全部放進 VRAM ({hw.vram_gb:.0f} GB)"
        if backend == "llama.cpp" and need <= budget + hw.ram_gb * 0.5:
            return "tight", f"{n},VRAM {hw.vram_gb:.0f} GB 不足,需部分 offload 到 RAM,速度較慢"
        return "no", f"{n},超過 VRAM {hw.vram_gb:.0f} GB" + (
            "(vLLM 無法 offload)" if backend == "vllm" else " 與可用 RAM")
    if hw.kind == "apple":
        if need <= hw.ram_gb * 0.7:
            return "ok", f"{n},統一記憶體 {hw.ram_gb:.0f} GB 足夠"
        if need <= hw.ram_gb * 0.85:
            return "tight", f"{n},接近統一記憶體上限 ({hw.ram_gb:.0f} GB)"
        return "no", f"{n},超過統一記憶體 {hw.ram_gb:.0f} GB"
    if need <= hw.ram_gb * 0.7:
        return "tight", f"{n},僅 CPU 推論 (RAM {hw.ram_gb:.0f} GB),速度慢"
    return "no", f"{n},超過 RAM {hw.ram_gb:.0f} GB"


def offload_layers(hw: HW, e: Entry, quant: str, ctx: int) -> int:
    """llama.cpp -ngl: everything when the model fits, a share of the layers when it does not."""
    if hw.kind == "cpu":
        return 0
    w, kv, ov = estimate(e, quant, ctx, "llama.cpp")
    budget = hw.ram_gb * 0.7 if hw.kind == "apple" else hw.vram_gb * (0.9 if hw.shared else 0.92)
    if w + kv + ov <= budget:
        return 99
    return max(0, min(e.layers, int(e.layers * (budget - kv - ov) / w)))


def recommend(hw: HW, catalog: dict[str, Entry], backend: str, ctx: int | None = None) -> list[Rec]:
    out = []
    for e in catalog.values():
        if backend == "vllm" and (e.role != "chat" or not e.vllm_repo):
            continue
        c = (ctx or e.context) if e.role == "chat" else min(ctx or e.context, e.context)
        best: Rec | None = None
        for q in e.quants:
            w, kv, ov = estimate(e, q, c, backend)
            v, why = judge(hw, w + kv + ov, backend)
            r = Rec(e, q, w, kv, ov, v, why)
            if best is None or (RANK[v], -w) < (RANK[best.verdict], -best.weights_gb):
                best = r
            if backend == "vllm":
                break
        if best:
            out.append(best)
    return sorted(out, key=lambda r: (r.entry.role, RANK[r.verdict], -r.entry.params_b))


def search(catalog: dict[str, Entry], query: str) -> list[Entry]:
    q = query.lower()
    return [e for e in catalog.values()
            if q in e.id.lower() or q in e.hf_repo.lower() or q in e.title.lower()
            or any(q in t for t in e.tags) or q == e.role]


def check_id(model_id: str) -> str | None:
    try:
        safe_relpath(model_id)
    except DownloadError as e:
        return str(e)
    return None


# ---- manager ---------------------------------------------------------------------
class ModelManager:
    def __init__(self, cfg: Config, runner: Runner = default_runner,
                 client_factory: Callable[[Config], LLMClient] = OpenAICompatClient,
                 transport=None, say: Callable[[str], None] = lambda s: None,
                 on_progress=None, catalog: dict[str, Entry] | None = None):
        self.cfg, self.runner, self.client_factory = cfg, runner, client_factory
        self.transport, self.say, self.on_progress = transport, say, on_progress
        self.catalog = catalog if catalog is not None else load_catalog()
        self.dir = Path(cfg.models.dir).expanduser() if cfg.models.dir else home_dir() / "models"
        self.deploy = ops.deploy_dir(cfg)
        self.reg_path, self.state_path = home_dir() / "models.json", home_dir() / "state.json"

    # registry / state
    def registry(self) -> dict[str, dict]:
        return _load(self.reg_path)

    def state(self) -> dict:
        return _load(self.state_path)

    def _save(self, path: Path, data) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
        os.replace(tmp, path)

    def _downloader(self) -> Downloader:
        return Downloader(Policy(self.cfg.models.hf_endpoint, self.cfg.models.extra_hosts),
                          self.transport, hf_token(), self.on_progress)

    # ---- pull --------------------------------------------------------------------
    def pull(self, model_id: str, quant: str | None = None, allow_unsafe: bool = False) -> dict:
        e = self.catalog.get(model_id)
        if not e:
            raise ModelError(f"unknown model id '{model_id}' (see `localcode model search`)")
        backend = self.cfg.backend
        dl = self._downloader()
        try:
            if backend == "llama.cpp":
                q = quant or ("Q4_K_M" if "Q4_K_M" in e.quants else next(iter(e.quants)))
                if q not in e.quants:
                    raise ModelError(f"quant '{q}' not available: {', '.join(e.quants)}")
                files = [(f, e.quants[q].sha256.get(f)) for f in e.quants[q].files]
                repo, fmt, size = e.hf_repo, "gguf", e.quants[q].size_gb * GB
                for f, _ in files:
                    self._format_ok(f, backend, allow_unsafe)
                    safe_relpath(f)
                files, size = self._resolve_gguf(dl, repo, q, files, size)
            else:
                q, repo, fmt = "safetensors", e.vllm_repo, "safetensors"
                if not repo:
                    raise ModelError("this catalog entry has no vLLM repo")
                files, size = self._list_vllm_files(dl, repo, allow_unsafe)
            for f, _ in files:
                safe_relpath(f)
            target = self.dir / f"{e.id}-{q}" if backend == "llama.cpp" else self.dir / e.id
            have = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
            self._check_disk(max(0, size - have))
            for i, (f, sha) in enumerate(files, 1):
                self.say(f"[{i}/{len(files)}] {f}")
                weight = f.lower().endswith((".gguf", ".safetensors", *(".bin", ".pt", ".pth", ".pkl")))
                dl.download_file(resolve_url(dl.policy, repo, f), dest_in(target, f), sha,
                                 need_hash=weight, label=f)
        except DownloadError as ex:
            raise ModelError(str(ex)) from None
        except httpx.HTTPError as ex:
            raise ModelError(f"network error: {type(ex).__name__}: {ex}") from None
        finally:
            dl.close()
        main = files[0][0] if fmt == "gguf" else ""
        rec = {"id": e.id, "role": e.role, "format": fmt, "quant": q, "dir": target.name,
               "main_file": main, "files": [f for f, _ in files], "repo": repo,
               "tool_calling": e.tool_calling, "parser": e.vllm_tool_parser, "pooling": e.pooling,
               "context": e.context, "imported": False}
        reg = self.registry()
        old = reg.get(e.id)
        reg[e.id] = rec
        self._save(self.reg_path, reg)
        if old and old["dir"] != rec["dir"] and not old.get("imported"):
            shutil.rmtree(self.dir / old["dir"], ignore_errors=True)
            if e.id in self.state().values():
                self.say(f"⚠ 使用中模型的量化已更換,請執行 localcode model use {e.id}")
        return rec

    def _resolve_gguf(self, dl: Downloader, repo: str, quant: str, files, size):
        """Check catalog file names against the hub's real listing. If they are wrong, pick the
        files of that quant (single file, or one complete shard set). Also yields sizes / hashes."""
        try:
            data = dl.get_json(f"{dl.policy.endpoint}/api/models/{repo}?blobs=true")
            listing = {s["rfilename"]: s for s in data["siblings"]}
        except (DownloadError, httpx.HTTPError, ValueError, KeyError, TypeError):
            return files, size  # e.g. a mirror without the API: trust the catalog
        wanted = dict(files)
        if not all(f in listing for f in wanted):
            ggufs = sorted(n for n in listing if n.lower().endswith(".gguf") and not check_id(n))
            tag = re.compile(rf"(?:^|[-._/]){re.escape(quant)}(?=[-._/])", re.I)
            groups: dict[str, list[str]] = {}
            for n in filter(tag.search, ggufs):
                groups.setdefault(re.sub(r"-\d{5}-of-(\d{5})\.gguf$", r"-of-\1", n), []).append(n)
            whole = [g for key, g in groups.items()
                     if not (m := re.search(r"-of-(\d{5})$", key)) or len(g) == int(m.group(1))]
            if not whole:
                raise ModelError(f"{repo} has no {quant} GGUF; available: "
                                 f"{', '.join(ggufs[:20]) or '(none)'}")
            chosen = min(whole, key=len)
            self.say(f"catalog 檔名與 {repo} 不符,改用:{', '.join(chosen)}")
            wanted = dict.fromkeys(chosen)
        out = [(f, sha or (listing[f].get("lfs") or {}).get("sha256")) for f, sha in wanted.items()]
        return out, sum(listing[f].get("size") or 0 for f in wanted) or size

    def _format_ok(self, name: str, backend: str, allow_unsafe: bool) -> None:
        r = check_format(name, backend, allow_unsafe)
        if r and r.startswith("warn:"):
            self.say(f"⚠ {name}: {r[5:].strip()}")
        elif r:
            raise ModelError(f"{name}: {r}")

    def _list_vllm_files(self, dl: Downloader, repo: str, allow_unsafe: bool):
        data = dl.get_json(f"{dl.policy.endpoint}/api/models/{repo}?blobs=true") or {}
        files, size, skipped_unsafe = [], 0, []
        for s in data.get("siblings", []):
            name = s.get("rfilename", "")
            try:
                safe_relpath(name)
            except DownloadError:
                continue  # silently skip anything with a suspicious name
            r = check_format(name, "vllm", allow_unsafe)
            if r and not r.startswith("warn:"):
                if "unsafe weight" in r:
                    skipped_unsafe.append(name)
                continue
            if r:
                self.say(f"⚠ {name}: {r[5:].strip()}")
            files.append((name, ((s.get("lfs") or {}).get("sha256"))))
            size += s.get("size") or 0
        if not any(f.endswith((".safetensors", *(".bin", ".pt", ".pth", ".pkl"))) for f, _ in files):
            hint = " (only unsafe formats found; use --allow-unsafe-format at your own risk)" \
                if skipped_unsafe else ""
            raise ModelError(f"no safetensors weights found in {repo}{hint}")
        return files, size

    def _check_disk(self, need_bytes: float) -> None:
        probe = self.dir
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = shutil.disk_usage(probe).free
        if free < need_bytes * 1.05 + 0.5 * GB:
            raise ModelError(f"not enough disk space: need ~{need_bytes / GB:.1f} GB, "
                             f"free {free / GB:.1f} GB")

    # ---- list / rm / import --------------------------------------------------------
    def rm(self, model_id: str, force: bool = False) -> None:
        reg = self.registry()
        rec = reg.get(model_id)
        if not rec:
            raise ModelError(f"model '{model_id}' is not installed")
        if model_id in self.state().values() and not force:
            raise ModelError("model is currently in use; switch first or pass --force")
        if not rec.get("imported"):
            d = dest_in(self.dir, rec["dir"])
            shutil.rmtree(d, ignore_errors=True)
        del reg[model_id]
        self._save(self.reg_path, reg)

    def import_model(self, path: Path, model_id: str, role: str = "chat", pooling: str = "mean",
                     tool_calling: bool = True, parser: str = "", allow_unsafe: bool = False) -> dict:
        if "/" in model_id or check_id(model_id):
            raise ModelError(f"invalid model id: {model_id!r}")
        path = path.expanduser().resolve()
        backend = self.cfg.backend
        if not path.exists():
            raise ModelError(f"not found: {path}")
        if backend == "llama.cpp" and not path.is_file():
            raise ModelError("llama.cpp import expects a .gguf file")
        if backend == "vllm" and path.is_file():
            raise ModelError("vLLM import expects a model directory")
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        names = [path.name] if path.is_file() else [str(p.relative_to(path)) for p in files]
        for n in names:
            try:
                safe_relpath(n)
            except DownloadError as e:
                raise ModelError(str(e)) from None
            self._format_ok(n, backend, allow_unsafe)
        if backend == "vllm" and not parser and role == "chat":
            raise ModelError("vLLM import needs --parser (the --tool-call-parser name)")
        target = self.dir / model_id
        if path.is_file():
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / path.name)
        else:
            shutil.copytree(path, target, dirs_exist_ok=True)
        rec = {"id": model_id, "role": role, "format": "gguf" if path.is_file() else "safetensors",
               "quant": "imported", "dir": model_id, "main_file": path.name if path.is_file() else "",
               "files": names, "repo": "", "tool_calling": tool_calling, "parser": parser,
               "pooling": pooling, "context": 16384, "imported": False,
               "sha256": sha256_file(target / path.name) if path.is_file() else ""}
        reg = self.registry()
        reg[model_id] = rec
        self._save(self.reg_path, reg)
        return rec

    # ---- use (with healthcheck + rollback) --------------------------------------------
    def use(self, model_id: str, ctx: int | None = None, force: bool = False,
            hw: HW | None = None) -> str:
        """Switch the active model. Returns a status message; raises ModelError on failure
        (after rolling back to the previous model)."""
        rec = self.registry().get(model_id)
        if not rec:
            raise ModelError(f"model '{model_id}' is not installed; run `localcode model pull`")
        backend, role = self.cfg.backend, rec["role"]
        want = "gguf" if (backend == "llama.cpp" or role == "embedding") else "safetensors"
        if rec["format"] != want:
            raise ModelError(f"incompatible: backend '{backend}' needs {want} but the model is "
                             f"{rec['format']} (change `backend` in config)")
        if role == "chat" and not rec.get("tool_calling") and not force:
            raise ModelError("model is not marked as supporting tool calling "
                             "(agent needs it); pass --force to use anyway")
        if role == "chat" and backend == "vllm" and not rec.get("parser"):
            raise ModelError("vLLM needs a tool-call parser for this model")
        ctx = ctx or rec.get("context") or 16384
        if hw is not None and rec["id"] in self.catalog and not force:
            e = self.catalog[rec["id"]]
            q = rec["quant"] if rec["quant"] in e.quants else next(iter(e.quants))
            w, kv, ov = estimate(e, q, ctx if role == "chat" else min(ctx, 2048), backend)
            v, why = judge(hw, w + kv + ov, backend)
            if v == "no":
                raise ModelError(f"model will not fit: {why} (use --force to try anyway)")
        service, profile = self._service(role, backend)
        env_path = self.deploy / ".env.models"
        prev_text = env_path.read_text() if env_path.is_file() else None
        gpu = ops.accel(self.deploy)
        ngl = 99 if gpu else 0
        if gpu and hw is not None and rec["id"] in self.catalog and rec["quant"] in \
                self.catalog[rec["id"]].quants:
            ngl = offload_layers(hw, self.catalog[rec["id"]], rec["quant"],
                                 ctx if role == "chat" else min(ctx, 2048))
            if role == "embedding" and hw.shared:
                ngl = 0
        updates = self._env_updates(rec, role, backend, ctx, ngl)
        merged = ops.read_env(env_path) | updates
        merged["MODELS_DIR"] = str(self.dir)
        ops.write_private(env_path, "# written by `localcode model use`\n"
                          + "".join(f"{k}={v}\n" for k, v in merged.items()))
        self.say(f"重啟服務 {service} …")
        try:
            err = self._restart_and_check(service, profile, role, gpu)
        except TimeoutError:
            err = "服務啟動逾時"
        except BaseException:  # Ctrl+C included: never leave a half-switched configuration
            self._rollback(env_path, prev_text, service, profile, gpu)
            raise
        if err:
            self.say(f"✗ {err}")
            self._rollback(env_path, prev_text, service, profile, gpu)
            raise ModelError(f"{err}; 已回滾到前一個模型設定")
        st = self.state()
        prev_id = st.get(role)
        st[role] = model_id
        self._save(self.state_path, st)
        msg = f"已切換 {role} 模型為 {model_id}"
        if role == "embedding" and prev_id and prev_id != model_id:
            msg += "\n⚠ embedding 模型已變更,既有向量索引需重建。"
        return msg

    @staticmethod
    def _service(role: str, backend: str) -> tuple[str, str]:
        if role == "embedding":
            return "llamacpp-embed", "llamacpp"
        return ("llamacpp-chat", "llamacpp") if backend == "llama.cpp" else ("vllm", "vllm")

    def _env_updates(self, rec, role, backend, ctx, ngl: int) -> dict[str, str]:
        if role == "embedding":
            return {"EMBED_MODEL_FILE": f"{rec['dir']}/{rec['main_file']}",
                    "EMBED_POOLING": rec.get("pooling", "mean"),
                    "EMBED_NGL": str(ngl if backend == "llama.cpp" else 0)}
        if backend == "llama.cpp":
            return {"CHAT_MODEL_FILE": f"{rec['dir']}/{rec['main_file']}", "CHAT_CTX": str(ctx),
                    "CHAT_NGL": str(ngl)}
        return {"VLLM_MODEL": f"/models/{rec['dir']}", "VLLM_TOOL_PARSER": rec["parser"],
                "CHAT_CTX": str(ctx)}  # trust_remote_code is never enabled

    def _compose(self, profile: str, gpu: str, *args: str) -> tuple[int, str]:
        g = gpu if self.cfg.backend == "llama.cpp" else ""
        return self.runner(ops.compose_cmd(self.deploy, [profile], g, *args), 1800)

    def _restart_and_check(self, service, profile, role, gpu) -> str | None:
        rc, out = self._compose(profile, gpu, "up", "-d", "--force-recreate", "--wait", service)
        if rc != 0:
            return f"服務啟動/healthcheck 失敗: {out.strip()[-200:]}"
        client = self.client_factory(self.cfg)
        if role == "chat":
            bad = [c for c in ops.check_tool_calling(self.cfg, client) if c.status == "fail"]
            if bad:
                return f"{bad[0].name}: {bad[0].detail or bad[0].hint}"
        else:
            c = ops.check_embedding(client)
            if c.status != "ok":
                return f"{c.name}: {c.detail}"
        return None

    def _rollback(self, env_path: Path, prev_text, service, profile, gpu) -> None:
        if prev_text is None:
            env_path.unlink(missing_ok=True)
        else:
            ops.write_private(env_path, prev_text)
        try:
            rc, _ = self._compose(profile, gpu, "up", "-d", "--force-recreate", "--wait", service)
        except TimeoutError:
            rc = 1
        self.say("已回滾並重啟前一個模型" if rc == 0 else "⚠ 回滾後服務仍未就緒,請執行 localcode doctor")


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
