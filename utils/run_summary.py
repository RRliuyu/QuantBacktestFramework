"""Helpers for building run summary output."""

from typing import Any, Dict

import pandas as pd


def build_run_summary(
    results: Dict[str, Any],
    summary_df: Any,
    run_id: str,
    output_dir: str,
) -> Dict[str, Any]:
    """Compute summary metrics from results and summary table."""
    if not isinstance(summary_df, pd.DataFrame):
        summary_df = pd.DataFrame(summary_df or {})
    win_rate_series = summary_df["win_rate"] if ("win_rate" in summary_df.columns) else pd.Series(dtype=float)
    if not win_rate_series.empty:
        avg_value = win_rate_series.mean()
        med_value = win_rate_series.median()
        avg_win_rate = float(avg_value) if pd.notna(avg_value) else None
        median_win_rate = float(med_value) if pd.notna(med_value) else None
    else:
        avg_win_rate = None
        median_win_rate = None
    trade_total = int(summary_df["trade_count"].sum()) if ("trade_count" in summary_df.columns) else 0
    return {
        "run_id": run_id,
        "output_dir": output_dir,
        "total_return": float(results.get("total_return") or 0.0),
        "annualized_return": float(results.get("annualized_return") or 0.0),
        "sharpe": float(results.get("sharpe") or 0.0),
        "max_drawdown": float(results.get("max_drawdown") or 0.0),
        "calmar": float(results.get("calmar") or 0.0),
        "avg_win_rate": avg_win_rate,
        "median_win_rate": median_win_rate,
        "total_trade_count": trade_total,
    }
