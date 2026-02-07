"""
Trend/Range 状态机回测执行器
====================================
按题述要求实现的状态机策略：使用 SMA20/50/200 与 MACD、CCI 指标判定，
在 t 日收盘生成信号，于 t+1 日开盘尝试成交，并支持可插拔的 can_fill 钩子。
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data.calendar import align_data_to_calendar, build_trading_calendar
from engine.pipeline import DataPipeline
from utils.timers import TimingManager

from utils.version import VERSION  # 复用版本号标识


StateFn = Callable[["StateMachineOrder", pd.Series], bool]


@dataclass
class StateMachineSettings:
    """状态机策略参数配置"""

    warmup_bars: int = 220
    capital_per_stock: float = 200_000.0
    commission_rate: float = 0.0003
    slippage_rate: float = 0.0005
    cancel_wait_buy_on_forced_exit: bool = True


@dataclass
class StateMachineOrder:
    """描述等待成交的订单"""

    ts_code: str
    side: str  # BUY or SELL
    style: str  # trend / range / exit
    reason: str
    signal_date: pd.Timestamp


@dataclass
class StateMachineTrade:
    """记录已成交的订单"""

    signal_date: pd.Timestamp
    exec_date: pd.Timestamp
    side: str
    price: float
    quantity: float
    reason: str
    pnl_pct: float
    holding_days: Optional[int]


def default_can_fill(order: StateMachineOrder, day_row: pd.Series) -> bool:
    """默认撮合逻辑：总是成交"""
    _ = order, day_row
    return True


def _load_can_fill(config: dict, logger) -> StateFn:
    """从配置加载 can_fill 钩子，未提供时回退到默认实现"""
    exec_cfg = config.get("state_machine", {})
    can_fill_path = (exec_cfg.get("can_fill") or {}).get("callable")
    if not can_fill_path:
        return default_can_fill
    try:
        module_name, func_name = can_fill_path.split(":")
        module = importlib.import_module(module_name)
        func = getattr(module, func_name)
        logger.info("can_fill 钩子已加载: %s", can_fill_path)
        return func
    except Exception as exc:  # pragma: no cover - 仅异常路径
        logger.error("加载 can_fill 失败，改用默认实现: %s", exc)
        return default_can_fill


class TrendRangeStateMachine:
    """单支股票的状态机执行器"""

    STATES = ["S_INIT", "S_FLAT", "S_WAIT_BUY_TREND", "S_WAIT_BUY_RANGE", "S_LONG", "S_WAIT_SELL"]

    def __init__(
        self,
        ts_code: str,
        frame: pd.DataFrame,
        settings: StateMachineSettings,
        can_fill: StateFn,
    ) -> None:
        self.ts_code = ts_code
        self.frame = frame
        self.settings = settings
        self.can_fill = can_fill

    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
        """执行状态机，返回 (trade_df, equity_df, summary_row)"""
        df = self.frame.copy()
        df = df.astype(float, errors="ignore")
        close = df["close"]
        open_px = df["open"]
        high = df["high"]
        low = df["low"]
        index = df.index

        sma20 = close.rolling(window=20, min_periods=20).mean()
        sma50 = close.rolling(window=50, min_periods=50).mean()
        sma200 = close.rolling(window=200, min_periods=200).mean()

        fast = close.ewm(span=12, adjust=False).mean()
        slow = close.ewm(span=26, adjust=False).mean()
        dif = fast - slow
        dea = dif.ewm(span=9, adjust=False).mean()
        hist = dif - dea

        typ_price = (high + low + close) / 3.0
        typ_ma = typ_price.rolling(window=20, min_periods=20).mean()
        abs_dev = typ_price.rolling(window=20, min_periods=20).apply(self._mean_abs_dev, raw=True)
        denom = 0.015 * abs_dev
        cci = (typ_price - typ_ma) / denom
        cci = cci.replace([np.inf, -np.inf], np.nan)

        trend_gap = (sma50 - sma200).abs() / close.replace(0, np.nan)
        slope200 = (sma200 - sma200.shift(20)).abs() / sma200.replace(0, np.nan)
        trend_regime = ((trend_gap >= 0.03) | (slope200 >= 0.015)).fillna(False)
        range_regime = (~trend_regime).fillna(False)
        trend_filter = ((close > sma200) & (sma50 >= sma200)).fillna(False)

        state = "S_INIT"
        pending_order: Optional[StateMachineOrder] = None
        below_count = 0

        cash = self.settings.capital_per_stock
        shares = 0.0
        entry_price = None
        entry_date = None

        equity_values: List[float] = []
        position_flags: List[float] = []
        cash_values: List[float] = []
        share_values: List[float] = []
        state_series: List[str] = []
        trades: List[StateMachineTrade] = []

        for idx, current_date in enumerate(index):
            row = df.iloc[idx]
            open_price = open_px.iloc[idx]

            # 开盘阶段：若有待成交订单，尝试用 t 日 open 成交
            if state in {"S_WAIT_BUY_TREND", "S_WAIT_BUY_RANGE"} and pending_order and pending_order.side == "BUY":
                if self.can_fill(pending_order, row):
                    shares, cash, entry_price = self._execute_buy(open_price, cash)
                    entry_date = pending_order.signal_date
                    trades.append(
                        StateMachineTrade(
                            signal_date=pending_order.signal_date,
                            exec_date=current_date,
                            side="BUY",
                            price=entry_price or open_price,
                            quantity=shares,
                            reason=pending_order.reason,
                            pnl_pct=0.0,
                            holding_days=None,
                        )
                    )
                    state = "S_LONG"
                    pending_order = None
            elif state == "S_WAIT_SELL" and pending_order and pending_order.side == "SELL" and shares > 0:
                if self.can_fill(pending_order, row):
                    sell_price, cash_gain = self._execute_sell(open_price, shares)
                    cash += cash_gain
                    pnl_pct = 0.0
                    holding_days = None
                    if entry_price:
                        pnl_pct = (sell_price - entry_price) / entry_price
                    if entry_date:
                        holding_days = (current_date - entry_date).days
                    trades.append(
                        StateMachineTrade(
                            signal_date=pending_order.signal_date,
                            exec_date=current_date,
                            side="SELL",
                            price=sell_price,
                            quantity=shares,
                            reason=pending_order.reason,
                            pnl_pct=pnl_pct,
                            holding_days=holding_days,
                        )
                    )
                    shares = 0.0
                    entry_price = None
                    entry_date = None
                    state = "S_FLAT"
                    pending_order = None

            # 指标、信号计算
            sma20_now = sma20.iloc[idx]
            sma50_now = sma50.iloc[idx]
            sma200_now = sma200.iloc[idx]
            dif_now = dif.iloc[idx]
            dea_now = dea.iloc[idx]
            hist_now = hist.iloc[idx]
            cci_now = cci.iloc[idx]
            close_now = close.iloc[idx]

            if pd.notna(sma20_now) and pd.notna(close_now) and close_now < sma20_now:
                below_count += 1
            else:
                below_count = 0

            hist_prev = hist.iloc[idx - 1] if idx > 0 else np.nan
            close_prev = close.iloc[idx - 1] if idx > 0 else np.nan
            sma20_prev = sma20.iloc[idx - 1] if idx > 0 else np.nan
            cci_prev = cci.iloc[idx - 1] if idx > 0 else np.nan

            cross_close_sma20 = (
                pd.notna(close_now)
                and pd.notna(sma20_now)
                and pd.notna(close_prev)
                and pd.notna(sma20_prev)
                and close_now > sma20_now
                and close_prev <= sma20_prev
            )
            hist_up = pd.notna(hist_now) and pd.notna(hist_prev) and hist_now > hist_prev
            cci_cross_above_minus100 = (
                pd.notna(cci_now)
                and pd.notna(cci_prev)
                and cci_now > -100
                and cci_prev <= -100
            )
            cci_cross_below_plus100 = (
                pd.notna(cci_now)
                and pd.notna(cci_prev)
                and cci_now < 100
                and cci_prev >= 100
            )

            forced_exit = False
            if pd.notna(close_now) and pd.notna(sma200_now) and close_now < sma200_now:
                forced_exit = True
            if pd.notna(sma50_now) and pd.notna(sma200_now) and sma50_now < sma200_now:
                forced_exit = True

            trend_entry = (
                trend_regime.iloc[idx]
                and trend_filter.iloc[idx]
                and cross_close_sma20
                and pd.notna(dif_now)
                and pd.notna(dea_now)
                and dif_now > dea_now
                and hist_up
            )
            trend_exit = (
                (pd.notna(close_now) and pd.notna(sma50_now) and close_now < sma50_now)
                or (pd.notna(dif_now) and pd.notna(dea_now) and dif_now < dea_now)
                or (below_count >= 2)
            )
            range_entry = (
                range_regime.iloc[idx]
                and cci_cross_above_minus100
                and pd.notna(close_now)
                and pd.notna(sma20_now)
                and close_now >= sma20_now
                and hist_up
            )
            range_exit = (
                cci_cross_below_plus100
                or (pd.notna(close_now) and pd.notna(sma20_now) and close_now < sma20_now)
                or (pd.notna(dif_now) and pd.notna(dea_now) and dif_now < dea_now)
            )

            # 状态迁移
            if state == "S_INIT":
                if idx >= self.settings.warmup_bars:
                    state = "S_FLAT"
            elif state == "S_FLAT":
                if trend_entry:
                    pending_order = StateMachineOrder(
                        ts_code=self.ts_code,
                        side="BUY",
                        style="trend",
                        reason="TrendEntry",
                        signal_date=current_date,
                    )
                    state = "S_WAIT_BUY_TREND"
                elif range_entry:
                    pending_order = StateMachineOrder(
                        ts_code=self.ts_code,
                        side="BUY",
                        style="range",
                        reason="RangeEntry",
                        signal_date=current_date,
                    )
                    state = "S_WAIT_BUY_RANGE"
            elif state == "S_LONG":
                if forced_exit:
                    pending_order = StateMachineOrder(
                        ts_code=self.ts_code,
                        side="SELL",
                        style="exit",
                        reason="ForcedExit",
                        signal_date=current_date,
                    )
                    state = "S_WAIT_SELL"
                elif trend_regime.iloc[idx] and trend_exit:
                    pending_order = StateMachineOrder(
                        ts_code=self.ts_code,
                        side="SELL",
                        style="trend",
                        reason="TrendExit",
                        signal_date=current_date,
                    )
                    state = "S_WAIT_SELL"
                elif range_regime.iloc[idx] and range_exit:
                    pending_order = StateMachineOrder(
                        ts_code=self.ts_code,
                        side="SELL",
                        style="range",
                        reason="RangeExit",
                        signal_date=current_date,
                    )
                    state = "S_WAIT_SELL"
            elif state in {"S_WAIT_BUY_TREND", "S_WAIT_BUY_RANGE"}:
                if forced_exit and self.settings.cancel_wait_buy_on_forced_exit:
                    pending_order = None
                    state = "S_FLAT"

            equity = cash + shares * close_now if pd.notna(close_now) else cash
            equity_values.append(float(equity))
            position_flags.append(1.0 if shares > 0 else 0.0)
            cash_values.append(float(cash))
            share_values.append(float(shares))
            state_series.append(state)

        equity_df = pd.DataFrame(
            {
                "equity": equity_values,
                "position": position_flags,
                "cash": cash_values,
                "shares": share_values,
                "state": state_series,
            },
            index=index,
        )

        trade_records = [
            {
                "trade_date": trade.exec_date,
                "ts_code": self.ts_code,
                "side": trade.side,
                "quantity": trade.quantity,
                "price": trade.price,
                "signal_reason": trade.reason,
                "signal_date": trade.signal_date,
                "pnl_pct": trade.pnl_pct,
                "holding_days": trade.holding_days,
            }
            for trade in trades
        ]
        trade_df = pd.DataFrame(trade_records, columns=[
            "trade_date",
            "ts_code",
            "side",
            "quantity",
            "price",
            "signal_reason",
            "signal_date",
            "pnl_pct",
            "holding_days",
        ])

        summary = self._summarize_symbol(self.ts_code, equity_df, trade_df)
        return trade_df, equity_df, summary

    @staticmethod
    def _summarize_symbol(ts_code: str, equity_df: pd.DataFrame, trade_df: pd.DataFrame) -> Dict[str, float]:
        equity = equity_df["equity"]
        total_return = equity.iloc[-1] / equity.iloc[0] - 1 if len(equity) > 1 else 0.0
        annualized = (1 + total_return) ** (252 / max(len(equity), 1)) - 1 if len(equity) > 1 else 0.0
        returns = equity.pct_change().fillna(0.0)
        volatility = returns.std()
        sharpe = (returns.mean() / volatility * np.sqrt(252)) if volatility and volatility > 0 else 0.0
        rolling = equity.cummax()
        drawdown = equity / rolling - 1
        max_drawdown = drawdown.min() if not drawdown.empty else 0.0
        wins = trade_df[(trade_df["side"] == "SELL") & (trade_df["pnl_pct"] > 0)]
        sells = trade_df[trade_df["side"] == "SELL"]
        win_rate = len(wins) / len(sells) if len(sells) > 0 else 0.0
        avg_hold = sells["holding_days"].dropna().mean() if not sells.empty else 0.0
        return {
            "ts_code": ts_code,
            "total_return": float(total_return),
            "annualized_return": float(annualized),
            "win_rate": float(win_rate),
            "max_drawdown": float(max_drawdown),
            "sharpe": float(sharpe),
            "trade_count": int(len(sells)),
            "average_holding_days": float(avg_hold) if avg_hold == avg_hold else 0.0,
        }

    def _execute_buy(self, open_price: float, cash: float) -> Tuple[float, float, Optional[float]]:
        if open_price <= 0:
            return 0.0, cash, None
        slippage_price = open_price * (1 + self.settings.slippage_rate)
        if slippage_price <= 0:
            return 0.0, cash, None
        gross_per_share = slippage_price
        denom = gross_per_share * (1 + self.settings.commission_rate)
        if denom <= 0:
            return 0.0, cash, None
        shares = cash / denom
        shares = max(shares, 0.0)
        cost = shares * gross_per_share
        fee = cost * self.settings.commission_rate
        remaining_cash = max(cash - cost - fee, 0.0)
        return shares, remaining_cash, gross_per_share

    def _execute_sell(self, open_price: float, shares: float) -> Tuple[float, float]:
        if open_price <= 0 or shares <= 0:
            return open_price, 0.0
        slippage_price = open_price * (1 - self.settings.slippage_rate)
        proceeds = shares * slippage_price
        fee = proceeds * self.settings.commission_rate
        return slippage_price, max(proceeds - fee, 0.0)

    @staticmethod
    def _mean_abs_dev(window: np.ndarray) -> float:
        if window.size == 0:
            return np.nan
        mean_val = window.mean()
        return float(np.mean(np.abs(window - mean_val)))

class TrendRangeStateMachineRunner:
    """多标的状态机策略执行器"""

    def __init__(self, config: dict, run_id: str, logger) -> None:
        self.config = config
        self.run_id = run_id
        self.logger = logger
        self.timers = TimingManager()
        self.data_pipeline = DataPipeline(config=config, run_id=run_id, logger=logger)
        self.settings = self._resolve_settings()
        self.can_fill = _load_can_fill(config, logger)

    def _resolve_settings(self) -> StateMachineSettings:
        sm_cfg = self.config.get("state_machine", {})
        return StateMachineSettings(
            warmup_bars=int(sm_cfg.get("warmup_bars", 220)),
            capital_per_stock=float(sm_cfg.get("capital_per_stock", 200_000.0)),
            commission_rate=float(sm_cfg.get("commission_rate", 0.0003)),
            slippage_rate=float(sm_cfg.get("slippage_rate", 0.0005)),
            cancel_wait_buy_on_forced_exit=bool(sm_cfg.get("cancel_wait_buy_on_forced_exit", True)),
        )

    def run(self) -> Dict[str, any]:
        """执行完整回测并返回结果，结构与 Backtester.run 基本一致"""
        with self.timers.time_section("load_data", prefer_cuda=False):
            stocklist_df = self.data_pipeline.load_stocklist()
            universe = self.data_pipeline.select_universe(stocklist_df)
            raw_data = self.data_pipeline.fetch_market_data(universe)
            time_cfg = self.config.get("time_range", {})
            calendar = build_trading_calendar(
                raw_data,
                time_cfg.get("start"),
                time_cfg.get("end"),
                self.logger,
            )
            aligned_data = align_data_to_calendar(raw_data, calendar, self.logger)
            panel_data = {ts: df.set_index("trade_date") for ts, df in aligned_data.items()}

        trade_details: Dict[str, pd.DataFrame] = {}
        equity_tables: Dict[str, pd.DataFrame] = {}
        summary_rows: List[Dict[str, float]] = []
        combined_equity: Optional[pd.Series] = None

        for idx, (ts_code, frame) in enumerate(panel_data.items(), start=1):
            self.logger.info("状态机执行: %s (%s/%s)", ts_code, idx, len(panel_data))
            engine = TrendRangeStateMachine(ts_code, frame, self.settings, self.can_fill)
            trade_df, equity_df, summary = engine.run()
            trade_details[ts_code] = trade_df
            equity_tables[ts_code] = equity_df
            summary_rows.append(summary)
            if combined_equity is None:
                combined_equity = equity_df["equity"].copy()
            else:
                combined_equity = combined_equity.add(equity_df["equity"], fill_value=0.0)

        summary_df = pd.DataFrame(summary_rows)
        if not summary_df.empty:
            summary_df.sort_values("total_return", ascending=False, inplace=True)
            summary_df["rank"] = range(1, len(summary_df) + 1)
        portfolio_stats = self._summarize_portfolio(combined_equity)

        return {
            "trade_details": trade_details,
            "equity_tables": equity_tables,
            "summary_table": summary_df,
            "total_return": portfolio_stats["total_return"],
            "annualized_return": portfolio_stats["annualized_return"],
            "sharpe": portfolio_stats["sharpe"],
            "max_drawdown": portfolio_stats["max_drawdown"],
            "calmar": portfolio_stats["calmar"],
            "version": VERSION,
            "parameter_snapshot": self.config,
            "timings": self.timers.export_summary(),
        }

    @staticmethod
    def _summarize_portfolio(equity: Optional[pd.Series]) -> Dict[str, float]:
        if equity is None or equity.empty:
            return {"total_return": 0.0, "annualized_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "calmar": 0.0}
        total_return = equity.iloc[-1] / equity.iloc[0] - 1 if len(equity) > 1 else 0.0
        annualized = (1 + total_return) ** (252 / max(len(equity), 1)) - 1 if len(equity) > 1 else 0.0
        returns = equity.pct_change().fillna(0.0)
        volatility = returns.std()
        sharpe = (returns.mean() / volatility * np.sqrt(252)) if volatility and volatility > 0 else 0.0
        rolling = equity.cummax()
        drawdown = equity / rolling - 1
        max_drawdown = drawdown.min() if not drawdown.empty else 0.0
        calmar = (annualized / abs(max_drawdown)) if max_drawdown < 0 else 0.0
        return {
            "total_return": float(total_return),
            "annualized_return": float(annualized),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_drawdown),
            "calmar": float(calmar),
        }
