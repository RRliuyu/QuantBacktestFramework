"""Shared config I/O helpers for CLI and utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_yaml_config(
    config_path: Optional[str],
    *,
    allow_missing: bool = True,
    allow_empty: bool = True,
    missing_message: Optional[str] = None,
    empty_message: Optional[str] = None,
    not_found_message: Optional[str] = None,
) -> Any:
    """Load YAML config with customizable missing/empty behaviors."""
    if not config_path:
        if allow_missing:
            return {}
        raise ValueError(missing_message or "未提供配置文件路径，请使用 --config-path 并参考 --help")
    path_obj = Path(config_path)
    if not path_obj.exists():
        message = not_found_message or f"配置文件未找到: {config_path}"
        raise FileNotFoundError(message)
    with path_obj.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        if allow_empty:
            return {}
        raise ValueError(empty_message or f"配置文件为空: {config_path}")
    if allow_empty:
        return data or {}
    return data


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep-merge dicts, preferring override values."""
    result: Dict[str, Any] = {}
    for key in base.keys() | override.keys():
        base_value = base.get(key)
        override_value = override.get(key)
        if isinstance(base_value, dict) and isinstance(override_value, dict):
            result[key] = deep_merge(base_value, override_value)
        elif override_value is not None:
            result[key] = override_value
        else:
            result[key] = base_value
    return result
