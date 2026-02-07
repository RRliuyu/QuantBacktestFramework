"""Run context helpers for main orchestration."""

import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def prepare_run_id(config: dict) -> str:
    """Resolve run_id from config/env and update metadata."""
    metadata = config.setdefault("metadata", {})
    run_id = metadata.get("run_id")
    if not run_id or str(run_id).strip() in {"", "SET_BY_CLI"}:
        env_run_id = os.environ.get("RUN_ID")
        if env_run_id and env_run_id.strip():
            run_id = env_run_id.strip()
        else:
            config_name = metadata.get("config_filename", "").strip()
            if not config_name:
                config_name = "run"
            safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in config_name)
            if not safe_name.strip("_-"):
                safe_name = "run"
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            run_id = f"{safe_name}_{timestamp}"
        metadata["run_id"] = run_id
    return run_id


def resolve_logging_config(config: dict, run_id: str) -> dict:
    """Expand logging directory placeholders and return a copy."""
    logging_cfg = dict(config.get("logging", {}))
    directory = logging_cfg.get("directory")
    if directory and "${RUN_ID}" in directory:
        logging_cfg["directory"] = directory.replace("${RUN_ID}", run_id)
    return logging_cfg


def setup_logger(log_config: dict) -> logging.Logger:
    """Initialize logger using runtime configuration."""
    level_str = log_config.get("level", "INFO")
    level_value = getattr(logging, str(level_str).upper(), logging.INFO)
    logger = logging.getLogger("quant_backtest_framework")
    logger.setLevel(level_value)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    directory = log_config.get("directory")
    if directory and directory not in {"", "SET_BY_CLI"}:
        log_path = Path(directory)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / "run.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    rotation = log_config.get("rotation")
    if rotation and rotation not in {"", "SET_BY_CLI"}:
        logger.warning("日志轮转需要调用者自行集成 loguru 或 RotatingFileHandler: %s", rotation)
    return logger
