"""Centralised configuration loading.

All tunable values live in YAML files under ``configs/``. Code never hard-codes
hyper-parameters; it calls :func:`load_config` and reads the relevant section.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_DIR: Path = PROJECT_ROOT / "configs"


def load_config(name: str) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` and return it as a dict."""
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve(path_like: str | os.PathLike) -> Path:
    """Resolve a path relative to the project root (portable across OSes)."""
    p = Path(path_like)
    return p if p.is_absolute() else PROJECT_ROOT / p
