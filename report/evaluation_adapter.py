"""Adapters for loading evaluation inputs from run directories."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from report.export import EQUITY_COLUMN_MAP, TRADE_COLUMN_MAP


@dataclass
class EvaluationInput:
    run_id: str
    strategy_name: str
    frequency: Optional[str]
    start_date: Optional[pd.Timestamp]
    end_date: Optional[pd.Timestamp]
    equity_curve: Optional[pd.Series]
    returns: Optional[pd.Series]
    trades: pd.DataFrame
    equity_by_symbol: Dict[str, pd.DataFrame]
    market_data: Dict[str, pd.DataFrame]
    meta: Dict[str, Any]


def _reverse_map(column_map: Dict[str, str]) -> Dict[str, str]:
    return {value: key for key, value in column_map.items()}


TRADE_COLUMN_MAP_REV = _reverse_map(TRADE_COLUMN_MAP)
EQUITY_COLUMN_MAP_REV = _reverse_map(EQUITY_COLUMN_MAP)


EXCHANGE_SUFFIX_MAP_REV = {
    "深市": ".SZ",
    "沪市": ".SH",
    "北交所": ".BJ",
    "港股": ".HK",
}


DEFER_NOTE_KEYWORDS = {
    "涨跌停受限": "limit_reject",
    "买入未满一日限制": "t_plus_one",
    "顺延成交": "success_defer",
}


def _normalize_ts_code(value: Any) -> Any:
    if value is None:
        return value
    text = str(value)
    for label, suffix in EXCHANGE_SUFFIX_MAP_REV.items():
        if text.endswith(label):
            return text[: -len(label)] + suffix
    return text


def _normalize_side(value: Any) -> Any:
    if value is None:
        return value
    text = str(value).strip().lower()
    if text in {"买入", "buy"}:
        return "buy"
    if text in {"卖出", "sell"}:
        return "sell"
    return text


def _normalize_defer_note(value: Any) -> Any:
    if value is None:
        return value
    text = str(value).strip()
    if text == "即时成交":
        return "filled"
    for keyword, reason in DEFER_NOTE_KEYWORDS.items():
        if keyword in text:
            match = re.search(r"(\d+)", text)
            if match:
                return f"{reason}_round_{match.group(1)}"
            return reason
    return text


def load_trades_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    rename_map = {col: TRADE_COLUMN_MAP_REV[col] for col in frame.columns if col in TRADE_COLUMN_MAP_REV}
    if rename_map:
        frame = frame.rename(columns=rename_map)
    if "ts_code" in frame.columns:
        frame["ts_code"] = frame["ts_code"].apply(_normalize_ts_code)
    if "side" in frame.columns:
        frame["side"] = frame["side"].apply(_normalize_side)
    if "defer_note" in frame.columns:
        frame["defer_note"] = frame["defer_note"].apply(_normalize_defer_note)
    if "trade_date" in frame.columns:
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    for col in ("quantity", "price", "notional", "fee", "stamp_duty", "slippage"):
        if col not in frame.columns:
            frame[col] = 0.0
    if "notional" in frame.columns:
        needs_fill = frame["notional"].isna() | (frame["notional"] == 0)
        if needs_fill.any():
            frame.loc[needs_fill, "notional"] = frame.loc[needs_fill, "price"].astype(float) * frame.loc[needs_fill, "quantity"].astype(float)
    for col in ("ts_code", "side", "defer_note"):
        if col not in frame.columns:
            frame[col] = None
    return frame


def load_equity_files(run_dir: Path) -> Dict[str, pd.DataFrame]:
    results: Dict[str, pd.DataFrame] = {}
    for file_path in run_dir.glob("权益曲线_*.csv"):
        match = re.match(r"权益曲线_(.+)_(.+)\.csv", file_path.name)
        symbol = match.group(1) if match else file_path.stem.replace("权益曲线_", "")
        ts_code = _normalize_ts_code(symbol)
        frame = pd.read_csv(file_path)
        rename_map = {col: EQUITY_COLUMN_MAP_REV[col] for col in frame.columns if col in EQUITY_COLUMN_MAP_REV}
        if rename_map:
            frame = frame.rename(columns=rename_map)
        if "交易日期" in frame.columns and "trade_date" not in frame.columns:
            frame = frame.rename(columns={"交易日期": "trade_date"})
        if "trade_date" in frame.columns:
            frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
            frame = frame.dropna(subset=["trade_date"])
            frame = frame.set_index("trade_date")
        results[ts_code] = frame
    return results


def load_metadata(run_dir: Path, run_id: Optional[str]) -> Dict[str, Any]:
    if run_id:
        path = run_dir / f"metadata_{run_id}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    metadata_files = list(run_dir.glob("metadata_*.json"))
    if metadata_files:
        return json.loads(metadata_files[0].read_text(encoding="utf-8"))
    return {}


def load_market_parquets(run_dir: Path) -> Dict[str, pd.DataFrame]:
    results: Dict[str, pd.DataFrame] = {}
    for file_path in run_dir.glob("*.parquet"):
        match = re.match(r".+_(?P<ts_code>\d{6}\.[A-Z]{2})_.+\.parquet", file_path.name)
        if not match:
            continue
        ts_code = match.group("ts_code")
        df = pd.read_parquet(file_path)
        if "trade_date" in df.columns:
            df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
            df = df.dropna(subset=["trade_date"])
            df = df.sort_values("trade_date").reset_index(drop=True)
        results[ts_code] = df
    return results


def _rebuild_equity_for_symbol(trades: pd.DataFrame, market_df: pd.DataFrame, capital: float) -> pd.DataFrame:
    if market_df is None or market_df.empty:
        return pd.DataFrame()
    frame = market_df.copy()
    if "trade_date" in frame.columns:
        frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
        frame = frame.dropna(subset=["trade_date"])
        frame = frame.sort_values("trade_date")
        frame = frame.set_index("trade_date")
    index = frame.index
    close = frame["close"].astype(float).ffill().bfill()
    trades_work = trades.copy()
    if not trades_work.empty:
        trade_dates = pd.to_datetime(trades_work["trade_date"], utc=True, errors="coerce")
        target_tz = index.tz
        if target_tz is None:
            trade_dates = trade_dates.dt.tz_convert(None)
        else:
            trade_dates = trade_dates.dt.tz_convert(target_tz)
        trades_work["trade_date"] = trade_dates
        trades_work = trades_work.dropna(subset=["trade_date"])
        trades_work["side"] = trades_work["side"].str.lower().fillna("buy")
        share_delta = pd.Series(
            np.where(trades_work["side"] == "buy", trades_work["quantity"], -trades_work["quantity"]),
            index=trades_work.index,
        )
        total_fee = trades_work[["fee", "stamp_duty", "slippage"]].sum(axis=1)
        cash_delta = np.where(
            trades_work["side"] == "buy",
            -(trades_work["notional"] + total_fee),
            trades_work["notional"] - total_fee,
        )
        trades_work["share_delta"] = share_delta
        trades_work["cash_delta"] = cash_delta
        grouped = trades_work.groupby("trade_date")[["share_delta", "cash_delta"]].sum().reindex(index, fill_value=0.0)
        share_changes = grouped["share_delta"].to_numpy(dtype=float, copy=False)
        cash_changes = grouped["cash_delta"].to_numpy(dtype=float, copy=False)
    else:
        share_changes = np.zeros(len(index), dtype=float)
        cash_changes = np.zeros(len(index), dtype=float)
    shares = np.zeros(len(index), dtype=float)
    cash = np.zeros(len(index), dtype=float)
    equity = np.zeros(len(index), dtype=float)
    ratio = np.zeros(len(index), dtype=float)
    exposure = np.zeros(len(index), dtype=float)
    daily_return = np.zeros(len(index), dtype=float)
    pnl_abs = np.zeros(len(index), dtype=float)
    current_shares = 0.0
    current_cash = capital
    prev_equity = capital
    prev_ratio = 0.0
    close_values = close.to_numpy(dtype=float, copy=False)
    for idx in range(len(index)):
        current_shares = max(0.0, current_shares + share_changes[idx])
        current_cash = max(0.0, current_cash + cash_changes[idx])
        holdings = current_shares * close_values[idx]
        current_equity = current_cash + holdings
        current_ratio = float(max(0.0, min(1.0, holdings / capital))) if capital > 0 else 0.0
        shares[idx] = current_shares
        cash[idx] = current_cash
        equity[idx] = current_equity
        ratio[idx] = current_ratio
        exposure[idx] = prev_ratio
        daily_return[idx] = (current_equity / prev_equity) - 1 if prev_equity > 0 else 0.0
        pnl_abs[idx] = current_equity - prev_equity
        prev_equity = current_equity
        prev_ratio = current_ratio
    return pd.DataFrame(
        {
            "equity": equity,
            "position": ratio,
            "exposure": exposure,
            "daily_return": daily_return,
            "pnl_abs": pnl_abs,
            "shares": shares,
            "cash": cash,
        },
        index=index,
    )


def infer_run_id(run_dir: Path) -> str:
    trade_files = list(run_dir.glob("成交明细_*.csv"))
    if trade_files:
        name = trade_files[0].name
        return name.replace("成交明细_", "").replace(".csv", "")
    return run_dir.name


def build_evaluation_input(run_dir: Path) -> EvaluationInput:
    run_id = infer_run_id(run_dir)
    trades_path = next(iter(run_dir.glob("成交明细_*.csv")), None)
    trades = load_trades_csv(trades_path) if trades_path else pd.DataFrame()
    equity_by_symbol = load_equity_files(run_dir)
    metadata = load_metadata(run_dir, run_id)
    strategy_name = metadata.get("parameters", {}).get("strategy", {}).get("name") if metadata else None
    frequency = metadata.get("parameters", {}).get("time_range", {}).get("frequency") if metadata else None
    market_data = load_market_parquets(run_dir)
    if not equity_by_symbol and market_data and not trades.empty:
        capital = float(metadata.get("parameters", {}).get("position_control", {}).get("per_stock_capital", 1_000_000.0)) if metadata else 1_000_000.0
        for ts_code, market_df in market_data.items():
            if "ts_code" in trades.columns:
                symbol_trades = trades[trades["ts_code"] == ts_code]
            else:
                symbol_trades = trades
            rebuilt = _rebuild_equity_for_symbol(symbol_trades, market_df, capital)
            if not rebuilt.empty:
                equity_by_symbol[ts_code] = rebuilt
    equity_curve = None
    returns = None
    if equity_by_symbol:
        combined = None
        for table in equity_by_symbol.values():
            if "equity" not in table.columns:
                continue
            series = table["equity"]
            combined = series if combined is None else combined.add(series, fill_value=0.0)
        if combined is not None:
            equity_curve = combined.sort_index()
            returns = equity_curve.pct_change().fillna(0.0)
    start_date = equity_curve.index.min() if equity_curve is not None else None
    end_date = equity_curve.index.max() if equity_curve is not None else None
    strategy_name = strategy_name or run_id
    return EvaluationInput(
        run_id=run_id,
        strategy_name=strategy_name,
        frequency=frequency,
        start_date=start_date,
        end_date=end_date,
        equity_curve=equity_curve,
        returns=returns,
        trades=trades,
        equity_by_symbol=equity_by_symbol,
        market_data=market_data,
        meta=metadata or {},
    )


def discover_run_dirs(root: Path) -> List[Path]:
    candidates = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        if list(path.glob("成交明细_*.csv")):
            candidates.append(path)
    return candidates
