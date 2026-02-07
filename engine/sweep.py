"""Parameter sweep helpers."""

from __future__ import annotations

import copy
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from utils.normalize import to_bool

SWEEP_SUMMARY_COLUMN_MAP_ZH = {
    "window": "窗口",
    "sma_threshold": "SMA阈值",
    "macd_threshold": "MACD阈值",
    "run_id": "运行ID",
    "output_dir": "输出目录",
    "total_return": "总收益",
    "annualized_return": "年化收益",
    "avg_win_rate": "平均胜率",
    "median_win_rate": "胜率中位数",
    "sharpe": "夏普比率",
    "max_drawdown": "最大回撤",
    "calmar": "卡玛比率",
    "total_trade_count": "总成交次数",
}


def run_parameter_sweep(base_config: dict, sweep_cfg: dict, run_single_fn) -> None:
    """Run parameter sweep combos and export summary."""
    sweep_type = (sweep_cfg.get("type") or "sma_window_range").lower()
    template = sweep_cfg.get("label_template") or "{config}_sma{window}"
    base_name = base_config.get("metadata", {}).get("config_filename", "sweep")
    continue_on_error = to_bool(sweep_cfg.get("continue_on_error"), default=False)
    combos = build_sweep_combos(sweep_type, sweep_cfg)
    if not combos:
        raise ValueError("parameter_sweep 未生成任何组合")
    sweep_records = []
    for combo in combos:
        iter_config = copy.deepcopy(base_config)
        iter_runtime = iter_config.setdefault("runtime", {})
        iter_runtime.pop("parameter_sweep", None)
        iter_config.setdefault("metadata", {})
        label = format_sweep_label(template, base_name, combo)
        iter_config["metadata"]["config_filename"] = label
        combo_desc = ", ".join(f"{key}={value}" for key, value in combo.items())
        print(f"[参数 Sweep] 开始运行 {combo_desc or 'default'}")
        try:
            apply_sweep_parameters(iter_config, sweep_type, combo, sweep_cfg)
            run_summary = run_single_fn(iter_config)
            if run_summary:
                record = dict(combo)
                record.update(run_summary)
                sweep_records.append(record)
        except Exception as exc:  # pragma: no cover - 批运行出现异常时标记并根据配置决定是否继续
            print(f"[参数 Sweep] 组合({combo_desc}) 失败: {exc}", file=sys.stderr)
            if not continue_on_error:
                raise
    summary_path = export_sweep_summary(sweep_records, base_name, sweep_cfg)
    if summary_path:
        print(f"[参数 Sweep] 参数汇总导出完成: {summary_path}")


def export_sweep_summary(records: List[dict], base_name: str, sweep_cfg: dict):
    """Write sweep comparison to CSV."""
    summary_enabled = to_bool(sweep_cfg.get("summary_csv"), default=True)
    if not summary_enabled or not records:
        return None
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dir_template = sweep_cfg.get("summary_output_dir") or "exports/sweep_summary"
    resolved_dir = (
        dir_template.replace("${CONFIG}", base_name)
        .replace("${TIMESTAMP}", timestamp)
        .replace("${DATE}", timestamp[:8])
    )
    base_path = Path(resolved_dir)
    base_path.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in base_name or "sweep")
    filename_template = sweep_cfg.get("summary_filename") or "{config}_sweep_{timestamp}.csv"
    filename = filename_template.format(config=safe_name, timestamp=timestamp)
    summary_frame = pd.DataFrame(records)
    if {"sma_threshold", "macd_threshold"}.issubset(summary_frame.columns):
        summary_frame.sort_values(["sma_threshold", "macd_threshold"], inplace=True)
    elif "window" in summary_frame.columns:
        summary_frame.sort_values("window", inplace=True)
    preferred_cols = [
        "window",
        "sma_threshold",
        "macd_threshold",
        "run_id",
        "output_dir",
        "total_return",
        "annualized_return",
        "avg_win_rate",
        "median_win_rate",
        "sharpe",
        "max_drawdown",
        "calmar",
        "total_trade_count",
    ]
    ordered = [col for col in preferred_cols if col in summary_frame.columns]
    trailing = [col for col in summary_frame.columns if col not in ordered]
    summary_frame = summary_frame[ordered + trailing]
    column_locale = str(sweep_cfg.get("summary_column_locale") or "en").strip().lower()
    rename_map = resolve_sweep_column_map(column_locale)
    if rename_map:
        summary_frame = summary_frame.rename(columns=rename_map)
    summary_path = base_path / filename
    summary_frame.to_csv(summary_path, index=False, encoding="utf-8")
    return summary_path


def build_sweep_combos(sweep_type: str, sweep_cfg: dict) -> List[Dict[str, Any]]:
    """Build sweep parameter combos."""
    if sweep_type in {"sma_window", "sma_window_range"}:
        windows = resolve_sma_windows(sweep_cfg)
        return [{"window": window} for window in windows]
    if sweep_type in {"sma_macd_threshold_grid", "sma_macd_grid"}:
        return resolve_sma_macd_grid(sweep_cfg)
    raise ValueError(f"暂未支持的 sweep type={sweep_type}")


def apply_sweep_parameters(config: dict, sweep_type: str, combo: Dict[str, Any], sweep_cfg: dict) -> None:
    """Apply sweep parameters to config."""
    if sweep_type in {"sma_window", "sma_window_range"}:
        apply_sma_window(config, int(combo["window"]))
        return
    if sweep_type in {"sma_macd_threshold_grid", "sma_macd_grid"}:
        apply_sma_macd_thresholds(config, combo)
        return
    raise ValueError(f"暂未支持的 sweep type={sweep_type}")


def resolve_sma_macd_grid(sweep_cfg: dict) -> List[Dict[str, Any]]:
    """Generate SMA/MACD threshold combinations."""
    sma_cfg = sweep_cfg.get("sma_thresholds") or sweep_cfg.get("sma_threshold")
    macd_cfg = sweep_cfg.get("macd_thresholds") or sweep_cfg.get("macd_threshold")
    sma_values = resolve_value_range(sma_cfg, "sma_thresholds")
    macd_values = resolve_value_range(macd_cfg, "macd_thresholds")
    combos: List[Dict[str, Any]] = []
    for sma_value in sma_values:
        for macd_value in macd_values:
            combos.append({"sma_threshold": sma_value, "macd_threshold": macd_value})
    return combos


def resolve_value_range(range_cfg: Any, field_name: str) -> List[Any]:
    """Convert values/start/end sweep config to list."""
    if range_cfg is None:
        raise ValueError(f"{field_name} 未配置")
    if isinstance(range_cfg, dict) and range_cfg.get("values") is not None:
        values = [val for val in range_cfg.get("values", []) if val is not None]
        if not values:
            raise ValueError(f"{field_name} values 为空")
        return [normalize_sweep_value(val) for val in values]
    if isinstance(range_cfg, (list, tuple)):
        values = [val for val in range_cfg if val is not None]
        if not values:
            raise ValueError(f"{field_name} 列表为空")
        return [normalize_sweep_value(val) for val in values]
    if not isinstance(range_cfg, dict):
        raise ValueError(f"{field_name} 需要为字典或列表")
    if "start" not in range_cfg or "end" not in range_cfg:
        raise ValueError(f"{field_name} 需要 start/end")
    start = normalize_sweep_value(range_cfg["start"])
    end = normalize_sweep_value(range_cfg["end"])
    step_raw = normalize_sweep_value(range_cfg.get("step", 1))
    if isinstance(step_raw, (int, float)) and step_raw == 0:
        raise ValueError(f"{field_name}.step 不能为 0")
    step = step_raw if step_raw else 1
    try:
        start_int = int(start)
        end_int = int(end)
        step_int = int(step)
        direction = 1 if end_int >= start_int else -1
        step_int = abs(step_int) * direction
        stop = end_int + direction
        return [int(value) for value in range(start_int, stop, step_int)]
    except (TypeError, ValueError):
        direction = 1.0 if float(end) >= float(start) else -1.0
        step_val = abs(float(step)) * direction
        values = []
        current = float(start)
        if direction > 0:
            condition = lambda val: val <= float(end) + 1e-9
        else:
            condition = lambda val: val >= float(end) - 1e-9
        while condition(current):
            values.append(normalize_sweep_value(current))
            current += step_val
        return values


def normalize_sweep_value(value: Any) -> Any:
    """Normalize sweep values to int/float where possible."""
    if isinstance(value, (int, float)):
        if isinstance(value, float) and abs(value - round(value)) < 1e-9:
            return int(round(value))
        return value
    try:
        numeric = float(value)
        if abs(numeric - round(numeric)) < 1e-9:
            return int(round(numeric))
        return numeric
    except (TypeError, ValueError):
        return value


def apply_sma_macd_thresholds(config: dict, combo: Dict[str, Any]) -> None:
    """Inject SMA/MACD thresholds into config."""
    thresholds = {
        "sma_threshold": combo.get("sma_threshold"),
        "macd_threshold": combo.get("macd_threshold"),
    }
    metadata = config.setdefault("metadata", {})
    metadata.update({key: val for key, val in thresholds.items() if val is not None})
    strategy_cfg = config.get("strategy")
    if isinstance(strategy_cfg, dict):
        rule_cfg = strategy_cfg.get("dsl_rules")
        if isinstance(rule_cfg, dict):
            format_structure_with_context(rule_cfg, thresholds)
        for key in ("description",):
            if isinstance(strategy_cfg.get(key), str):
                strategy_cfg[key] = format_template(strategy_cfg[key], thresholds)
    exec_graph = config.get("execution_graph")
    if isinstance(exec_graph, dict):
        format_structure_with_context(exec_graph, thresholds)


def format_structure_with_context(value: Any, context: Dict[str, Any]) -> Any:
    """Format strings inside dict/list structures."""
    if isinstance(value, dict):
        for key, val in value.items():
            value[key] = format_structure_with_context(val, context)
        return value
    if isinstance(value, list):
        for idx, item in enumerate(value):
            value[idx] = format_structure_with_context(item, context)
        return value
    return format_template(value, context)


def format_template(value: Any, context: Dict[str, Any]) -> Any:
    """Format string templates, skipping ${...} placeholders."""
    if isinstance(value, str):
        if "${" in value:
            return value
        if "{" in value and "}" in value:
            try:
                return value.format(**context)
            except (KeyError, ValueError):
                return value
    return value


def format_sweep_label(template: str, base_name: str, combo: Dict[str, Any]) -> str:
    """Generate sweep label from template."""
    label_context = {"config": base_name}
    label_context.update(combo)
    try:
        return template.format(**label_context)
    except Exception:
        suffix = "_".join(f"{key}{value}" for key, value in combo.items())
        return f"{base_name}_{suffix or 'run'}"


def resolve_sweep_column_map(locale: str) -> dict:
    """Return column name map by locale."""
    normalized = (locale or "").strip().lower()
    if normalized in {"zh", "cn", "zh_cn", "zh-cn", "chinese"}:
        return SWEEP_SUMMARY_COLUMN_MAP_ZH
    return {}


def resolve_sma_windows(sweep_cfg: dict) -> List[int]:
    """Resolve sweep windows for SMA."""
    if sweep_cfg.get("windows"):
        windows = [int(value) for value in sweep_cfg["windows"] if value is not None]
    else:
        if "start" not in sweep_cfg or "end" not in sweep_cfg:
            raise ValueError("parameter_sweep 需要 windows 或 start/end")
        start = int(sweep_cfg["start"])
        end = int(sweep_cfg["end"])
        step = int(sweep_cfg.get("step", 1) or 1)
        if step == 0:
            raise ValueError("parameter_sweep.step 不能为 0")
        direction = 1 if end >= start else -1
        step = abs(step) * direction
        stop = end + direction
        windows = list(range(start, stop, step))
    if not windows:
        raise ValueError("parameter_sweep 未生成任何窗口")
    return windows


def apply_sma_window(config: dict, window: int) -> None:
    """Update SMA window for indicator params and strategy."""
    indicator_cfg = config.setdefault("indicator_params", {}).setdefault("sma", {})
    indicator_cfg["window"] = int(window)
    strategy_cfg = config.setdefault("strategy", {})
    strategy_params = strategy_cfg.setdefault("params", {})
    strategy_params["slow_window"] = int(window)
    exec_graph = config.get("execution_graph", {})
    basis = exec_graph.get("signal_basis")
    if isinstance(basis, dict) and "ma" in basis:
        basis["ma"] = f"SMA({int(window)})"
