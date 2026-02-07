"""Strategy evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
TRADING_HOURS_PER_DAY = 6.5
TRADING_MINUTES_PER_DAY = 390


@dataclass
class EvaluationConfig:
    """Evaluation settings with sensible defaults."""

    risk_free_rate: float = 0.0
    bps_list: List[int] = field(default_factory=lambda: [0, 5, 10, 20])
    annualization_hint: Optional[str] = None
    score_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "return_quality": 0.30,
            "risk_control": 0.30,
            "cost_execution": 0.25,
            "robustness": 0.15,
        }
    )
    score_thresholds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "cagr": (0.0, 0.25),
            "sharpe": (0.0, 2.0),
            "vol": (0.10, 0.40),
            "max_drawdown": (-0.50, -0.10),
            "calmar": (0.0, 2.0),
            "turnover": (0.5, 5.0),
            "fill_fail_rate": (0.0, 0.10),
            "cost_cagr_drop": (0.0, 0.20),
            "segment_stability": (0.0, 0.15),
        }
    )


def infer_annual_factor(index: pd.Index, hint: Optional[str] = None) -> Tuple[int, str]:
    """Infer annualization factor from index or explicit hint."""
    if hint:
        hint = str(hint).lower().strip()
        if hint.endswith("d"):
            return TRADING_DAYS_PER_YEAR, hint
        if hint.endswith("h"):
            return int(TRADING_DAYS_PER_YEAR * TRADING_HOURS_PER_DAY), hint
        if hint.endswith("m"):
            return int(TRADING_DAYS_PER_YEAR * TRADING_MINUTES_PER_DAY), hint
    if len(index) < 2:
        return TRADING_DAYS_PER_YEAR, "1d"
    time_index = pd.to_datetime(index)
    deltas = time_index.to_series().diff().dropna()
    if deltas.empty:
        return TRADING_DAYS_PER_YEAR, "1d"
    median_seconds = deltas.median().total_seconds()
    if median_seconds >= 60 * 60 * 20:
        return TRADING_DAYS_PER_YEAR, "1d"
    if median_seconds >= 60 * 30:
        return int(TRADING_DAYS_PER_YEAR * TRADING_HOURS_PER_DAY), "1h"
    return int(TRADING_DAYS_PER_YEAR * TRADING_MINUTES_PER_DAY), "1m"


def compute_returns_from_equity(equity: pd.Series) -> pd.Series:
    equity = equity.astype(float)
    returns = equity.pct_change(fill_method=None).fillna(0.0)
    return returns


def compute_drawdown_stats(equity: pd.Series) -> Dict[str, Any]:
    if equity.empty:
        return {"max_drawdown": np.nan, "max_drawdown_duration": np.nan, "drawdown_start": None, "drawdown_end": None}
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    min_drawdown = float(drawdown.min()) if not drawdown.empty else np.nan
    min_idx = drawdown.idxmin() if not drawdown.empty else None
    if min_idx is None:
        return {"max_drawdown": min_drawdown, "max_drawdown_duration": np.nan, "drawdown_start": None, "drawdown_end": None}
    peak_idx = equity.loc[:min_idx].idxmax() if min_idx is not None else None
    if peak_idx is not None:
        start_loc = equity.index.get_loc(peak_idx)
        end_loc = equity.index.get_loc(min_idx)
        duration = max(end_loc - start_loc, 0)
    else:
        duration = np.nan
    current = 0
    max_duration = 0
    for value in drawdown:
        if value < 0:
            current += 1
        else:
            current = 0
        max_duration = max(max_duration, current)
    return {
        "max_drawdown": min_drawdown,
        "max_drawdown_duration": float(max_duration),
        "drawdown_start": peak_idx,
        "drawdown_end": min_idx,
    }


def compute_core_metrics(
    equity: pd.Series,
    returns: pd.Series,
    annual_factor: int,
    risk_free_rate: float,
) -> Dict[str, Any]:
    if equity.empty or returns.empty:
        return {
            "cagr": np.nan,
            "annualized_vol": np.nan,
            "sharpe": np.nan,
            "sortino": np.nan,
            "calmar": np.nan,
            "total_return": np.nan,
        }
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0 if len(equity) > 1 else 0.0
    n_periods = max(len(returns), 1)
    years = n_periods / annual_factor
    if equity.iloc[0] > 0 and years > 0:
        cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1.0
    else:
        cagr = np.nan
    vol = returns.std(ddof=0) * np.sqrt(annual_factor)
    rf_period = risk_free_rate / annual_factor
    excess = returns - rf_period
    sharpe = (excess.mean() / returns.std(ddof=0) * np.sqrt(annual_factor)) if returns.std(ddof=0) > 0 else np.nan
    downside = returns[returns < 0]
    downside_std = downside.std(ddof=0) * np.sqrt(annual_factor) if not downside.empty else np.nan
    sortino = (excess.mean() / downside_std * np.sqrt(annual_factor)) if downside_std and downside_std > 0 else np.nan
    drawdown_stats = compute_drawdown_stats(equity)
    max_drawdown = drawdown_stats["max_drawdown"]
    calmar = (cagr / abs(max_drawdown)) if max_drawdown is not None and max_drawdown < 0 else np.nan
    return {
        "cagr": float(cagr) if pd.notna(cagr) else np.nan,
        "annualized_vol": float(vol) if pd.notna(vol) else np.nan,
        "sharpe": float(sharpe) if pd.notna(sharpe) else np.nan,
        "sortino": float(sortino) if pd.notna(sortino) else np.nan,
        "calmar": float(calmar) if pd.notna(calmar) else np.nan,
        "total_return": float(total_return) if pd.notna(total_return) else np.nan,
        "max_drawdown": float(max_drawdown) if pd.notna(max_drawdown) else np.nan,
        "max_drawdown_duration": drawdown_stats.get("max_drawdown_duration"),
        "drawdown_start": drawdown_stats.get("drawdown_start"),
        "drawdown_end": drawdown_stats.get("drawdown_end"),
    }


def compute_monthly_stats(equity: pd.Series) -> Dict[str, Any]:
    if equity.empty:
        return {"monthly_win_rate": np.nan, "monthly_returns": []}
    equity_series = equity.copy()
    equity_series.index = pd.to_datetime(equity_series.index)
    monthly_equity = equity_series.resample("ME").last()
    monthly_returns = monthly_equity.pct_change(fill_method=None).dropna()
    if monthly_returns.empty:
        return {"monthly_win_rate": np.nan, "monthly_returns": []}
    win_rate = float((monthly_returns > 0).mean())
    return {
        "monthly_win_rate": win_rate,
        "monthly_returns": monthly_returns.to_list(),
    }


def _normalize_side(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    if text in {"buy", "b", "long", "买入"}:
        return "buy"
    if text in {"sell", "s", "short", "卖出"}:
        return "sell"
    return text


def build_trade_pnl(trades: pd.DataFrame) -> List[Dict[str, Any]]:
    if trades is None or trades.empty:
        return []
    trades = trades.copy()
    trades["side"] = trades["side"].apply(_normalize_side)
    trades = trades[trades["quantity"] > 0]
    if trades.empty:
        return []
    trades["trade_date"] = pd.to_datetime(trades["trade_date"], errors="coerce")
    trades = trades.dropna(subset=["trade_date"])
    trades.sort_values(["ts_code", "trade_date"], inplace=True)
    results: List[Dict[str, Any]] = []
    for ts_code, group in trades.groupby("ts_code"):
        open_lots: List[Dict[str, Any]] = []
        for _, row in group.iterrows():
            side = row["side"]
            qty = float(row["quantity"])
            price = float(row.get("price", 0.0) or 0.0)
            notional = float(row.get("notional", qty * price) or qty * price)
            fee = float(row.get("fee", 0.0) or 0.0)
            stamp = float(row.get("stamp_duty", 0.0) or 0.0)
            slippage = float(row.get("slippage", 0.0) or 0.0)
            if qty <= 0:
                continue
            if side == "buy":
                cost_per_share = (notional + fee + stamp + slippage) / qty
                open_lots.append({
                    "qty": qty,
                    "cost_per_share": cost_per_share,
                    "date": row["trade_date"],
                })
                continue
            if side != "sell":
                continue
            proceeds_per_share = (notional - fee - stamp - slippage) / qty
            remaining = qty
            while remaining > 0 and open_lots:
                lot = open_lots[0]
                match_qty = min(remaining, lot["qty"])
                pnl = (proceeds_per_share - lot["cost_per_share"]) * match_qty
                hold_days = (row["trade_date"] - lot["date"]).days
                results.append({
                    "ts_code": ts_code,
                    "pnl": pnl,
                    "holding_days": hold_days,
                })
                lot["qty"] -= match_qty
                remaining -= match_qty
                if lot["qty"] <= 0:
                    open_lots.pop(0)
    return results


def compute_trade_metrics(trades: pd.DataFrame, equity: pd.Series) -> Dict[str, Any]:
    if trades is None or trades.empty:
        return {
            "trade_count": 0,
            "win_rate": np.nan,
            "profit_factor": np.nan,
            "avg_win": np.nan,
            "avg_loss": np.nan,
            "expectancy": np.nan,
            "avg_holding_period": np.nan,
            "max_single_trade_loss": np.nan,
            "tail_trade_loss_avg": np.nan,
            "tail_trade_loss_p05": np.nan,
            "turnover": np.nan,
        }
    executed = trades[trades["quantity"] > 0].copy()
    trade_count = int(len(executed))
    pnl_records = build_trade_pnl(executed)
    if not pnl_records:
        return {
            "trade_count": trade_count,
            "win_rate": np.nan,
            "profit_factor": np.nan,
            "avg_win": np.nan,
            "avg_loss": np.nan,
            "expectancy": np.nan,
            "avg_holding_period": np.nan,
            "max_single_trade_loss": np.nan,
            "tail_trade_loss_avg": np.nan,
            "tail_trade_loss_p05": np.nan,
            "turnover": np.nan,
        }
    pnl_series = pd.Series([item["pnl"] for item in pnl_records], dtype=float)
    wins = pnl_series[pnl_series > 0]
    losses = pnl_series[pnl_series < 0]
    win_rate = float((pnl_series > 0).mean()) if not pnl_series.empty else np.nan
    profit_factor = float(wins.sum() / abs(losses.sum())) if not losses.empty else np.inf
    avg_win = float(wins.mean()) if not wins.empty else np.nan
    avg_loss = float(losses.mean()) if not losses.empty else np.nan
    expectancy = float(pnl_series.mean()) if not pnl_series.empty else np.nan
    holding_series = pd.Series([item["holding_days"] for item in pnl_records], dtype=float)
    avg_holding = float(holding_series.mean()) if not holding_series.empty else np.nan
    max_single_loss = float(pnl_series.min()) if not pnl_series.empty else np.nan
    tail_count = max(int(len(pnl_series) * 0.05), 1)
    tail_sorted = pnl_series.sort_values().head(tail_count)
    tail_avg = float(tail_sorted.mean()) if not tail_sorted.empty else np.nan
    tail_p05 = float(pnl_series.quantile(0.05)) if not pnl_series.empty else np.nan
    turnover = np.nan
    if equity is not None and not equity.empty:
        avg_equity = float(equity.mean())
        if avg_equity > 0:
            total_notional = float(executed["notional"].abs().sum())
            turnover = total_notional / avg_equity
    return {
        "trade_count": trade_count,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
        "avg_holding_period": avg_holding,
        "max_single_trade_loss": max_single_loss,
        "tail_trade_loss_avg": tail_avg,
        "tail_trade_loss_p05": tail_p05,
        "turnover": turnover,
    }


def compute_cost_stress(
    equity: pd.Series,
    trades: pd.DataFrame,
    bps_list: Iterable[int],
) -> Dict[str, Any]:
    if equity is None or equity.empty or trades is None or trades.empty:
        return {"scenarios": {}, "sensitivity": {}}
    executed = trades[trades["quantity"] > 0].copy()
    executed["trade_date"] = pd.to_datetime(executed["trade_date"], errors="coerce")
    executed = executed.dropna(subset=["trade_date"])
    executed.sort_values("trade_date", inplace=True)
    base_index = pd.to_datetime(equity.index)
    scenarios: Dict[str, Dict[str, float]] = {}
    for bps in bps_list:
        extra_cost = executed["notional"].abs() * float(bps) / 1e4
        cost_by_date = extra_cost.groupby(executed["trade_date"]).sum()
        cost_by_date = cost_by_date.reindex(base_index, fill_value=0.0)
        cumulative_cost = cost_by_date.cumsum().to_numpy()
        adjusted = equity.to_numpy(dtype=float) - cumulative_cost
        adjusted_series = pd.Series(adjusted, index=base_index)
        returns = compute_returns_from_equity(adjusted_series)
        annual_factor, _ = infer_annual_factor(adjusted_series.index)
        core = compute_core_metrics(adjusted_series, returns, annual_factor, 0.0)
        scenarios[str(bps)] = {
            "net_cagr": core["cagr"],
            "net_sharpe": core["sharpe"],
            "net_calmar": core["calmar"],
        }
    base_cagr = scenarios.get("0", {}).get("net_cagr")
    sensitivity = {}
    if base_cagr is not None and pd.notna(base_cagr):
        worst = scenarios.get("20") or scenarios.get(str(list(bps_list)[-1]))
        if worst:
            delta_cagr = base_cagr - worst.get("net_cagr", base_cagr)
            sensitivity["cagr_drop"] = float(delta_cagr)
    return {"scenarios": scenarios, "sensitivity": sensitivity}


def _defer_reason(note: Any) -> str:
    if not isinstance(note, str):
        return "unknown"
    text = note.strip().lower()
    if "limit_reject" in text or "涨跌停" in text:
        return "limit_reject"
    if "t_plus_one" in text or "t+1" in text or "买入未满一日" in text:
        return "t_plus_one"
    if "success_defer" in text or "顺延" in text:
        return "success_defer"
    return text or "unknown"


def compute_executability(
    trades: pd.DataFrame,
    equity_by_symbol: Optional[Dict[str, pd.DataFrame]] = None,
    market_data: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    if trades is None or trades.empty:
        return {
            "fill_fail_rate": np.nan,
            "defer_breakdown": {},
            "defer_total": 0,
            "suspension_days": np.nan,
            "limit_up_days": np.nan,
            "limit_down_days": np.nan,
            "capacity_ratio_mean": np.nan,
            "capacity_ratio_max": np.nan,
        }
    trade_work = trades.copy()
    trade_work["quantity"] = trade_work["quantity"].astype(float)
    defer_events = trade_work[trade_work["quantity"] <= 0]
    executed = trade_work[trade_work["quantity"] > 0]
    total_events = len(defer_events) + len(executed)
    fill_fail_rate = float(len(defer_events) / total_events) if total_events > 0 else np.nan
    breakdown: Dict[str, int] = {}
    for note in defer_events.get("defer_note", pd.Series(dtype=str)):
        key = _defer_reason(note)
        breakdown[key] = breakdown.get(key, 0) + 1

    suspension_days = np.nan
    limit_up_days = np.nan
    limit_down_days = np.nan
    capacity_mean = np.nan
    capacity_max = np.nan
    if equity_by_symbol and market_data:
        suspension = 0
        limit_up = 0
        limit_down = 0
        capacity_ratios: List[float] = []
        for ts_code, table in equity_by_symbol.items():
            market_df = market_data.get(ts_code)
            if market_df is None or market_df.empty:
                continue
            work = market_df.copy()
            if "trade_date" in work.columns:
                work["trade_date"] = pd.to_datetime(work["trade_date"], errors="coerce")
                work = work.dropna(subset=["trade_date"])
                work = work.sort_values("trade_date").set_index("trade_date")
            shares = table.get("shares") if isinstance(table, pd.DataFrame) else None
            if shares is None:
                continue
            aligned = shares.reindex(work.index).fillna(0.0)
            volume_col = "volume" if "volume" in work.columns else "vol" if "vol" in work.columns else None
            if volume_col:
                suspension += int(((aligned > 0) & (work[volume_col].fillna(0.0) <= 0)).sum())
            if "pre_close" in work.columns:
                limit_up_price = work["pre_close"] * 1.1
                limit_down_price = work["pre_close"] * 0.9
                close = work["close"]
                limit_up += int(((aligned > 0) & (close >= limit_up_price)).sum())
                limit_down += int(((aligned > 0) & (close <= limit_down_price)).sum())
        if not executed.empty and market_data:
            executed = executed.copy()
            executed["trade_date"] = pd.to_datetime(executed["trade_date"], errors="coerce")
            for _, row in executed.iterrows():
                ts_code = row.get("ts_code")
                market_df = market_data.get(ts_code)
                if market_df is None or market_df.empty:
                    continue
                work = market_df.copy()
                if "trade_date" in work.columns:
                    work["trade_date"] = pd.to_datetime(work["trade_date"], errors="coerce")
                    work = work.dropna(subset=["trade_date"])
                    work = work.sort_values("trade_date")
                date_mask = work["trade_date"] == row["trade_date"] if "trade_date" in work.columns else None
                if date_mask is None or not date_mask.any():
                    continue
                row_market = work.loc[date_mask].iloc[0]
                amount = row_market.get("amount")
                if amount and amount > 0:
                    capacity_ratios.append(float(row.get("notional", 0.0)) / float(amount))
        suspension_days = float(suspension)
        limit_up_days = float(limit_up)
        limit_down_days = float(limit_down)
        if capacity_ratios:
            capacity_mean = float(np.mean(capacity_ratios))
            capacity_max = float(np.max(capacity_ratios))
    return {
        "fill_fail_rate": fill_fail_rate,
        "defer_breakdown": breakdown,
        "defer_total": int(len(defer_events)),
        "suspension_days": suspension_days,
        "limit_up_days": limit_up_days,
        "limit_down_days": limit_down_days,
        "capacity_ratio_mean": capacity_mean,
        "capacity_ratio_max": capacity_max,
    }


def compute_segment_metrics(equity: pd.Series, risk_free_rate: float) -> Dict[str, Any]:
    if equity is None or equity.empty:
        return {"segments": [], "stability": np.nan}
    equity_series = equity.copy()
    equity_series.index = pd.to_datetime(equity_series.index)
    segments = []
    for year, group in equity_series.groupby(equity_series.index.year):
        if len(group) < 2:
            continue
        returns = compute_returns_from_equity(group)
        annual_factor, _ = infer_annual_factor(group.index, "1d")
        core = compute_core_metrics(group, returns, annual_factor, risk_free_rate)
        segments.append({
            "year": int(year),
            "cagr": core["cagr"],
            "max_drawdown": core["max_drawdown"],
            "sharpe": core["sharpe"],
        })
    if len(segments) >= 2:
        cagr_values = [seg["cagr"] for seg in segments if seg.get("cagr") is not None and pd.notna(seg["cagr"])]
        stability = float(np.std(cagr_values)) if cagr_values else np.nan
    else:
        stability = np.nan
    return {"segments": segments, "stability": stability}


def _score_linear(value: float, low: float, high: float, higher_is_better: bool = True) -> float:
    if value is None or pd.isna(value):
        return np.nan
    if higher_is_better:
        if value <= low:
            return 0.0
        if value >= high:
            return 100.0
        return 100.0 * (value - low) / (high - low)
    if value >= low:
        return 0.0
    if value <= high:
        return 100.0
    return 100.0 * (low - value) / (low - high)


def _safe_nanmean(values: Iterable[float]) -> float:
    valid = [value for value in values if value is not None and pd.notna(value)]
    if not valid:
        return np.nan
    return float(np.mean(valid))


def build_scorecard(metrics: Dict[str, Any], config: EvaluationConfig) -> Dict[str, Any]:
    thresholds = config.score_thresholds
    return_quality = _safe_nanmean([
        _score_linear(metrics.get("cagr"), *thresholds["cagr"], higher_is_better=True),
        _score_linear(metrics.get("sharpe"), *thresholds["sharpe"], higher_is_better=True),
    ])
    risk_control = _safe_nanmean([
        _score_linear(metrics.get("max_drawdown"), *thresholds["max_drawdown"], higher_is_better=False),
        _score_linear(metrics.get("annualized_vol"), *thresholds["vol"], higher_is_better=False),
    ])
    cost_execution = _safe_nanmean([
        _score_linear(metrics.get("fill_fail_rate"), *thresholds["fill_fail_rate"], higher_is_better=False),
        _score_linear(metrics.get("cost_cagr_drop"), *thresholds["cost_cagr_drop"], higher_is_better=False),
        _score_linear(metrics.get("turnover"), *thresholds["turnover"], higher_is_better=False),
    ])
    robustness = _safe_nanmean([
        _score_linear(metrics.get("segment_stability"), *thresholds["segment_stability"], higher_is_better=False),
    ])
    weights = config.score_weights
    scores = {
        "return_quality": return_quality,
        "risk_control": risk_control,
        "cost_execution": cost_execution,
        "robustness": robustness,
    }
    total_weight = 0.0
    total_score = 0.0
    for key, weight in weights.items():
        if pd.notna(scores.get(key)):
            total_weight += weight
            total_score += scores[key] * weight
    total_score = total_score / total_weight if total_weight > 0 else np.nan
    return {**scores, "total_score": total_score}


def build_diagnostics(metrics: Dict[str, Any]) -> List[str]:
    notes = []
    max_dd = metrics.get("max_drawdown")
    if max_dd is not None and pd.notna(max_dd) and max_dd < -0.3:
        notes.append("回撤偏大")
    sharpe = metrics.get("sharpe")
    if sharpe is not None and pd.notna(sharpe) and sharpe < 0.5:
        notes.append("夏普偏低")
    cost_drop = metrics.get("cost_cagr_drop")
    if cost_drop is not None and pd.notna(cost_drop) and cost_drop > 0.1:
        notes.append("成本敏感")
    fill_rate = metrics.get("fill_fail_rate")
    if fill_rate is not None and pd.notna(fill_rate) and fill_rate > 0.05:
        notes.append("成交失败偏多")
    stability = metrics.get("segment_stability")
    if stability is not None and pd.notna(stability) and stability > 0.1:
        notes.append("分段表现波动")
    return notes


def _to_markdown_table(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "_empty_"
    columns = [str(col) for col in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, divider]
    for _, row in frame.iterrows():
        values = [str(row[col]) for col in frame.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def render_markdown_report(
    summary_df: pd.DataFrame,
    scorecard_df: pd.DataFrame,
    details: Dict[str, Any],
) -> str:
    lines = []
    lines.append("# Strategy Evaluation Report")
    lines.append("")
    lines.append("## 策略排名")
    lines.append(_to_markdown_table(scorecard_df))
    lines.append("")
    lines.append("## 核心指标汇总")
    lines.append(_to_markdown_table(summary_df))
    lines.append("")
    lines.append("## 成本敏感度")
    for run_id, detail in details.items():
        stress = detail.get("cost_stress", {}).get("scenarios", {})
        if not stress:
            continue
        lines.append(f"### {run_id}")
        stress_df = pd.DataFrame.from_dict(stress, orient="index").reset_index().rename(columns={"index": "bps"})
        stress_df = stress_df.rename(
            columns={
                "bps": "成本(bps)",
                "net_cagr": "净年化收益",
                "net_sharpe": "净夏普",
                "net_calmar": "净卡玛",
            }
        )
        lines.append(_to_markdown_table(stress_df))
    lines.append("")
    lines.append("## 成交失败统计")
    for run_id, detail in details.items():
        exec_stats = detail.get("executability", {})
        lines.append(
            f"- {run_id}: fill_fail_rate={exec_stats.get('fill_fail_rate')} defer_total={exec_stats.get('defer_total')} "
            f"suspension_days={exec_stats.get('suspension_days')} limit_up_days={exec_stats.get('limit_up_days')} "
            f"limit_down_days={exec_stats.get('limit_down_days')} capacity_mean={exec_stats.get('capacity_ratio_mean')}"
        )
    lines.append("")
    lines.append("## 分段表现")
    for run_id, detail in details.items():
        segments = detail.get("segments", {}).get("segments", [])
        if not segments:
            continue
        lines.append(f"### {run_id}")
        seg_df = pd.DataFrame(segments).rename(
            columns={"year": "年份", "cagr": "年化收益", "max_drawdown": "最大回撤", "sharpe": "夏普"}
        )
        lines.append(_to_markdown_table(seg_df))
    lines.append("")
    lines.append("## 指标口径说明")
    lines.append("- 年化因子默认按交易日 252 估算，若频率非日线则基于时间差推断。")
    lines.append("- 成本压力测试在成交明细基础上追加 bps 成本，不改撮合逻辑。")
    lines.append("- 成交失败统计基于 defer_note 记录，顺延事件计入失败比率。")
    return "\n".join(lines)
