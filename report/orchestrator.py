"""Report and chart orchestration helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from report.charts import generate_stock_report
from report.export import export_reports
from utils.normalize import to_bool


def export_reports_bundle(
    run_id: str,
    config: dict,
    results: Dict[str, Any],
    summary_df: pd.DataFrame,
    *,
    default_trades: bool,
    default_equity: bool,
    default_summary: bool,
    default_summary_cn: bool,
    default_metadata: bool,
    include_gpu_state: bool,
) -> str:
    """Export summary/equity/trade files and return output directory."""
    export_cfg = config.get("export", {})
    output_dir = export_cfg.get("output_dir", f"exports/{run_id}").replace("${RUN_ID}", run_id)
    metadata = {
        "run_id": run_id,
        "version": results.get("version"),
        "parameters": results.get("parameter_snapshot"),
        "timings": results.get("timings"),
        "totals": {
            "total_return": results.get("total_return"),
            "annualized_return": results.get("annualized_return"),
            "sharpe": results.get("sharpe"),
            "max_drawdown": results.get("max_drawdown"),
            "calmar": results.get("calmar"),
        },
    }
    if include_gpu_state:
        metadata["gpu_state"] = results.get("gpu_state")
    trades_flag = to_bool(export_cfg.get("trades_csv"), default=default_trades)
    equity_flag = to_bool(export_cfg.get("equity_csv"), default=default_equity)
    summary_flag = to_bool(export_cfg.get("summary_csv"), default=default_summary)
    summary_cn_flag = to_bool(export_cfg.get("summary_cn_csv"), default=default_summary_cn)
    metadata_flag = to_bool(export_cfg.get("metadata_json"), default=default_metadata)
    export_reports(
        run_id=run_id,
        output_dir=output_dir,
        trades=results.get("trade_details", {}),
        equity_tables=results.get("equity_tables", {}),
        summary=summary_df,
        metadata=metadata,
        write_trades=trades_flag,
        write_equity=equity_flag,
        write_summary=summary_flag,
        write_summary_cn=summary_cn_flag,
        write_metadata=metadata_flag,
    )
    return output_dir


def export_charts_if_enabled(
    run_id: str,
    config: dict,
    results: Dict[str, Any],
    *,
    output_dir: str,
    strategy_plot_indicators: Optional[List[str]],
    logger,
) -> None:
    """Generate charts based on config and results."""
    chart_cfg = config.get("charts", {})
    charts_enabled = to_bool(chart_cfg.get("enabled"), default=bool(chart_cfg))
    if charts_enabled and chart_cfg:
        charts_dir = chart_cfg.get("output_dir", output_dir).replace("${RUN_ID}", run_id)
        Path(charts_dir).mkdir(parents=True, exist_ok=True)
        indicator_outputs = results.get("indicator_outputs", {})
        equity_tables = results.get("equity_tables", {})
        aligned_data = results.get("aligned_data", {})
        trade_details = results.get("trade_details", {})
        strategy_indicator_only = str(chart_cfg.get("strategy_indicator_only", "true")).lower() != "false"
        strategy_plot_keys = strategy_plot_indicators or []
        for ts_code, price_df in aligned_data.items():
            if ts_code not in equity_tables:
                continue
            chart_data = price_df.copy()
            equity_df = equity_tables[ts_code].reset_index().rename(columns={"index": "trade_date"})
            chart_data = chart_data.merge(
                equity_df[["trade_date", "position", "equity"]],
                on="trade_date",
                how="left",
            )
            indicators = dict(indicator_outputs.get(ts_code, {}))
            indicators["Position.target"] = equity_tables[ts_code]["position"]
            indicators["Equity.curve"] = equity_tables[ts_code]["equity"]
            trades_df = trade_details.get(ts_code, pd.DataFrame())
            if strategy_indicator_only and strategy_plot_keys:
                desired_keys = [key for key in strategy_plot_keys if key in indicators]
            else:
                cfg_str = chart_cfg.get("indicators_on_chart")
                if isinstance(cfg_str, str) and cfg_str.strip():
                    desired_keys = [key.strip() for key in cfg_str.split(",") if key.strip() in indicators]
                else:
                    desired_keys = [
                        key for key in indicators.keys() if not key.startswith("Position.") and not key.startswith("Equity.")
                    ]
            if not desired_keys:
                desired_keys = [
                    key for key in indicators.keys() if not key.startswith("Position.") and not key.startswith("Equity.")
                ]
            generate_stock_report(
                run_id=run_id,
                ts_code=ts_code,
                data=chart_data,
                indicators=indicators,
                indicator_keys=desired_keys,
                equity_table=equity_tables[ts_code],
                trades=trades_df,
                output_dir=charts_dir,
                chart_cfg=chart_cfg,
            )
        logger.info("图表导出完成，输出目录: %s", charts_dir)
    elif chart_cfg and not charts_enabled:
        logger.info("图表导出已禁用：charts.enabled=false")
