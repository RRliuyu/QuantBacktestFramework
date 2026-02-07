"""Helper utilities extracted from Backtester."""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from engine.broker import BrokerConfig, TradeOrder
from engine.position import PositionConfig, PyramidConfig, RiskControlConfig
from utils.normalize import to_bool, to_int


def safe_int(value: Any, default: int = 0) -> int:
    """Safely normalize a value to int."""
    return to_int(value, default=default)


def normalize_bool(value: Any, default: bool = False) -> bool:
    """Normalize boolean-like config values."""
    return to_bool(value, default=default)


def record_slowest(slowest: List[Tuple[str, float]], ts_code: str, elapsed: float, limit: int = 5) -> List[Tuple[str, float]]:
    """Maintain a top-N slowest list."""
    slowest.append((ts_code, elapsed))
    slowest.sort(key=lambda item: item[1], reverse=True)
    if len(slowest) > limit:
        slowest.pop()
    return slowest


def build_position_config(pos_cfg: Dict[str, Any], risk_cfg: Dict[str, Any]) -> PositionConfig:
    """Build PositionConfig from config sections."""
    pyramid_cfg_raw = pos_cfg.get("pyramid")
    pyramid_cfg = None
    if pyramid_cfg_raw:
        pyramid_cfg = PyramidConfig(
            mode=pyramid_cfg_raw.get("mode", "add"),
            step=float(pyramid_cfg_raw.get("step", 0.1)),
            max_step=int(pyramid_cfg_raw.get("max_step", 3)),
            cooldown=int(pyramid_cfg_raw.get("cooldown", 0)),
        )
    risk_conf = None
    if risk_cfg:
        risk_conf = RiskControlConfig(
            atr_multiplier=float(risk_cfg.get("atr_multiplier", 0.0)),
            max_drawdown=float(risk_cfg.get("max_drawdown", -0.1)),
            take_profit=float(risk_cfg.get("take_profit", 0.0)),
            time_stop=int(risk_cfg.get("time_stop", 0)),
            time_take=int(risk_cfg.get("time_take", 0)),
        )
    return PositionConfig(
        base_mode=pos_cfg.get("mode", "fixed_ratio"),
        base_value=float(pos_cfg.get("base_value", 1.0)),
        pyramid=pyramid_cfg,
        risk=risk_conf,
    )


def build_price_arrays(frame: Optional[pd.DataFrame], target_index: pd.Index) -> Dict[str, np.ndarray]:
    """Prebuild price arrays for faster access."""
    arrays: Dict[str, np.ndarray] = {}
    if frame is None or frame.empty:
        return arrays
    for field in ("low", "close", "open", "high"):
        if field in frame.columns:
            aligned = frame[field].reindex(target_index)
            arrays[field] = aligned.to_numpy(dtype=float, copy=False)
    return arrays


def ratio_below_lot_threshold(
    delta_ratio: float,
    idx: int,
    price_arrays: Dict[str, np.ndarray],
    broker_config: BrokerConfig,
) -> bool:
    """Check if theoretical order size falls below lot size."""
    lot_size = max(int(broker_config.lot_size or 1), 1)
    capital = float(broker_config.capital_per_stock or 0.0)
    if lot_size <= 1 or capital <= 0.0 or not price_arrays:
        return False
    best_price = None
    for key in ("low", "close", "open", "high"):
        values = price_arrays.get(key)
        if values is None or idx >= len(values):
            continue
        price = values[idx]
        if price and price > 0 and (best_price is None or price < best_price):
            best_price = price
    if best_price is None:
        return False
    theoretical_qty = (capital * delta_ratio) / best_price
    return theoretical_qty < lot_size - 1e-9


def position_curve_to_orders(
    position_curve: pd.Series,
    ts_code: str,
    broker_config: BrokerConfig,
    price_arrays: Dict[str, np.ndarray],
) -> List[TradeOrder]:
    """Convert target position curve to trade orders."""
    orders: List[TradeOrder] = []
    prev_ratio = 0.0
    ratios = position_curve.to_numpy(dtype=float, copy=False)
    index = position_curve.index
    reason_map = getattr(position_curve, "attrs", {}).get("reasons", {})
    try:
        order_lag_days = int(getattr(broker_config, "order_lag_days", 0) or 0)
    except (TypeError, ValueError):
        order_lag_days = 0
    order_lag_days = max(order_lag_days, 0)
    total_points = len(index)
    logger = logging.getLogger("engine.backtester")
    for idx, ratio in enumerate(ratios):
        delta = ratio - prev_ratio
        if abs(delta) < 1e-6:
            prev_ratio = ratio
            continue
        abs_delta = abs(delta)
        if ratio_below_lot_threshold(abs_delta, idx, price_arrays, broker_config):
            prev_ratio = ratio
            continue
        side = "buy" if delta > 0 else "sell"
        signal_ts = index[idx]
        exec_idx = idx + order_lag_days
        if exec_idx >= total_points:
            if order_lag_days > 0:
                logger.warning(
                    "订单因执行延迟无法落地: 标的=%s 信号日=%s 延迟=%s",
                    ts_code,
                    signal_ts,
                    order_lag_days,
                )
            prev_ratio = ratio
            continue
        exec_ts = index[exec_idx]
        if side == "buy":
            denom = max(1.0 - prev_ratio, 1e-6)
            order_fraction = min(max(abs_delta / denom, 0.0), 1.0)
        else:
            denom = max(prev_ratio, 1e-6)
            order_fraction = min(max(abs_delta / denom, 0.0), 1.0)
        signal_reason = reason_map.get(signal_ts, "entry" if delta > 0 else "exit")
        orders.append(
            TradeOrder(
                trade_date=exec_ts,
                ts_code=ts_code,
                side=side,
                target_ratio=order_fraction,
                reason=signal_reason,
            )
        )
        prev_ratio = ratio
    return orders


def hash_data(equity_curves: Dict[str, pd.Series]) -> str:
    """Compute SHA256 hash for equity curves."""
    sha = hashlib.sha256()
    for ts_code in sorted(equity_curves):
        curve = equity_curves[ts_code].fillna(0.0)
        sha.update(ts_code.encode("utf-8"))
        sha.update(curve.to_numpy().tobytes())
    return sha.hexdigest()
