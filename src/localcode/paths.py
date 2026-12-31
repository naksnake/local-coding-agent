"""Project-root path sandbox and sensitive-file policy."""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path


class PathError(Exception):
    pass


SENSITIVE_NAMES = {".env", ".envrc", ".netrc", ".pgpass", ".npmrc", ".pypirc", ".htpasswd",
                   ".git-credentials", "credentials", "credentials.json"}
SENSITIVE_GLOBS = [".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.kdbx", "*.jks", "*.keystore", "id_rsa*",
                   "id_dsa*", "id_ecdsa*", "id_ed25519*"]
SENSITIVE_DIRS = {".ssh", ".gnupg", ".aws", ".kube"}
# Writing here could run code on the host (git hooks / config) or change localcode's own settings.
WRITE_PROTECTED_DIRS = {".git", ".localcode"}
SAFE_SUFFIXES = (".example", ".sample", ".template", ".pub")
IGNORE_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
               ".pytest_cache", ".ruff_cache", ".localcode"}

# Best-effort check of shell commands that mention sensitive files.
SENSITIVE_CMD_RE = re.compile(
    r"""(?:^|[\s/='"])(?:
        \.env(?:\.(?!example\b|sample\b|template\b)[\w.-]+)?(?=$|[\s'";|&)])
        |\.ssh(?=$|[\s/'";|&)])|\.gnupg\b|\.aws/credentials|\.netrc\b
        |id_(?:rsa|dsa|ecdsa|ed25519)(?!\.pub)\b
    )""",
    re.X | re.I,
)


def is_sensitive(path: Path | str) -> bool:
    p = Path(str(path).lower())  # macOS file systems are case-insensitive
    if any(part in SENSITIVE_DIRS for part in p.parts):
        return True
    name = p.name
    if name.endswith(SAFE_SUFFIXES):
        return False
    return name in SENSITIVE_NAMES or any(fnmatch.fnmatchcase(name, g) for g in SENSITIVE_GLOBS)


def resolve_in_root(root: Path, raw: str, *, allow_sensitive: bool = False) -> Path:
    """Resolve `raw` (relative or absolute) and ensure it stays inside `root`.

    Symlinks are resolved first, so a link pointing outside the root is rejected.
    """
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise PathError("invalid path")
    root_r = Path(os.path.realpath(root))
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = root_r / p
    resolved = Path(os.path.realpath(p))
    if resolved != root_r and not resolved.is_relative_to(root_r):
        raise PathError(f"path escapes project root: {raw}")
    if not allow_sensitive and (is_sensitive(resolved) or is_sensitive(p)):
        raise PathError(f"access to sensitive file is blocked: {raw}")
    return resolved
