"""catalog.toml loading (built-in + ~/.localcode/catalog.toml override)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import home_dir


class Quant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    files: list[str]
    size_gb: float
    sha256: dict[str, str] = Field(default_factory=dict)


class Entry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    role: Literal["chat", "embedding"]
    title: str = ""
    hf_repo: str
    vllm_repo: str = ""
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    context: int = 16384
    tool_calling: bool = False
    vllm_tool_parser: str = ""
    pooling: str = "mean"
    query_prefix: str = ""  # embedding models that expect task prefixes
    document_prefix: str = ""
    quants: dict[str, Quant] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


def _read(path: Path) -> list[Entry]:
    if not path.is_file():
        return []
    with path.open("rb") as f:
        return [Entry.model_validate(m) for m in tomllib.load(f).get("model", [])]


def load_catalog() -> dict[str, Entry]:
    out = {e.id: e for e in _read(Path(__file__).with_name("catalog.toml"))}
    out.update({e.id: e for e in _read(home_dir() / "catalog.toml")})
    return out
