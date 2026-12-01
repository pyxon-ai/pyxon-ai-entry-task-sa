"""Minimal ``.env`` loader (stdlib only).

Values already present in the process environment win, so a deployment's real
environment is never overridden by a stale file. Values are never logged.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: str | Path = ".env") -> list[str]:
    """Load ``KEY=VALUE`` lines into ``os.environ``; return the keys that were set."""
    file = Path(path)
    if not file.is_file():
        return []
    loaded = []
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ and value:
            os.environ[key] = value
            loaded.append(key)
    return loaded
