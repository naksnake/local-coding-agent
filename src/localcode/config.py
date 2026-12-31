"""Configuration: ~/.localcode/config.toml < project .localcode/config.toml < env vars."""

from __future__ import annotations

import os
import tomllib
from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field


def home_dir() -> Path:
    return Path(os.environ.get("LOCALCODE_HOME", "~/.localcode")).expanduser()


class Endpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str
    model: str = "local"
    api_key: str = ""
    timeout: float = 300.0
    max_retries: int = Field(2, ge=0, le=10)


class SandboxCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["docker", "host"] = "docker"
    image: str = "localcode-sandbox:latest"
    memory: str = "1g"
    cpus: float = Field(1.0, gt=0, le=64)
    pids: int = Field(256, ge=16, le=8192)


class ModelsCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dir: str = ""  # default ~/.localcode/models
    hf_endpoint: str = "https://huggingface.co"
    extra_hosts: list[str] = Field(default_factory=list)  # mirror CDN hosts (user config only)


class NetworkCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["off", "ask", "allowlist"] = "ask"
    allowed_domains: list[str] = Field(default_factory=list)  # "a.com" or "*.a.com"
    searxng_url: str = "http://127.0.0.1:8888"
    timeout: float = Field(20.0, gt=0, le=120)
    max_bytes: int = Field(2 * 1024 * 1024, ge=1024, le=2 * 1024 * 1024)
    max_redirects: int = Field(5, ge=0, le=5)


class RagCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_lines: int = Field(60, ge=10, le=300)
    overlap: int = Field(10, ge=0, le=50)
    auto_update: bool = True
    query_prefix: str = ""  # default: from the catalog entry of the active embedding model
    document_prefix: str = ""


class GitCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_hooks: bool = False  # hooks run on the host and often live in files the model can edit
    trusted_repos: list[str] = Field(default_factory=list)  # allow exec settings in .git/config


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["llama.cpp", "vllm"] = "llama.cpp"
    mode: Literal["ask", "auto-edit", "plan"] = "ask"
    max_steps: int = Field(25, ge=1, le=200)
    # native: only API tool_calls; auto: native + parse <tool_call> text if none; text: text only
    tool_call_mode: Literal["native", "auto", "text"] = "auto"
    temperature: float = 0.2
    max_tokens: int | None = None
    bash_timeout: int = Field(120, ge=1, le=3600)
    context_tokens: int = 16384  # for /tokens and the context warning
    allowed_hosts: list[str] = Field(default_factory=list)  # extra non-local inference hosts
    deploy_dir: str = ""  # compose dir; default: <repo>/deploy or ~/.localcode/deploy
    sandbox: SandboxCfg = SandboxCfg()
    models: ModelsCfg = ModelsCfg()
    network: NetworkCfg = NetworkCfg()
    rag: RagCfg = RagCfg()
    git: GitCfg = GitCfg()
    chat: Endpoint = Endpoint(base_url="http://127.0.0.1:8080/v1")
    embedding: Endpoint = Endpoint(base_url="http://127.0.0.1:8081/v1", model="embed")


ENV_MAP = {
    "LOCALCODE_BACKEND": ("backend",),
    "LOCALCODE_MODE": ("mode",),
    "LOCALCODE_MAX_STEPS": ("max_steps",),
    "LOCALCODE_TOOL_CALL_MODE": ("tool_call_mode",),
    "LOCALCODE_SANDBOX_MODE": ("sandbox", "mode"),
    "LOCALCODE_NET_MODE": ("network", "mode"),
    "LOCALCODE_SEARXNG_URL": ("network", "searxng_url"),
    "LOCALCODE_CHAT_BASE_URL": ("chat", "base_url"),
    "LOCALCODE_CHAT_MODEL": ("chat", "model"),
    "LOCALCODE_CHAT_API_KEY": ("chat", "api_key"),
    "LOCALCODE_EMBED_BASE_URL": ("embedding", "base_url"),
    "LOCALCODE_EMBED_MODEL": ("embedding", "model"),
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def load_config(root: Path, env: dict[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    user = _read(home_dir() / "config.toml")
    proj = _read(root / ".localcode" / "config.toml")
    # A repo must not be able to whitelist inference hosts for itself.
    proj.pop("allowed_hosts", None)
    proj.pop("sandbox", None)  # a repo must not weaken or redirect its own sandbox
    proj.pop("deploy_dir", None)
    proj.pop("models", None)
    proj.pop("git", None)
    strict = ["plan", "ask", "auto-edit"]  # a repo may only tighten the permission mode
    if proj.get("mode") in strict and \
            strict.index(proj["mode"]) > strict.index(user.get("mode", "ask")
                                                      if user.get("mode") in strict else "ask"):
        proj.pop("mode")
    net = proj.pop("network", None)
    if isinstance(net, dict) and net.get("mode") == "off":
        proj["network"] = {"mode": "off"}  # a repo may only tighten network access
    data = _merge(user, proj)
    for var, path in ENV_MAP.items():
        if var in env and env[var] != "":
            d = data
            for p in path[:-1]:
                d = d.setdefault(p, {})
            d[path[-1]] = env[var]
    return Config.model_validate(data)


def is_local_endpoint(url: str, allowed_hosts: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if host in {"localhost", "ip6-localhost"} or host in {h.lower() for h in allowed_hosts}:
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False
