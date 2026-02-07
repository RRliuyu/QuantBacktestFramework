# 整体运行逻辑: 实现端到端回测流程，串联数据准备、指标计算、策略信号、仓位管理、撮合执行与结果汇总
import json  # 本行作用: 引入 json 以保存参数快照
import math  # 本行作用: 引入 math 计算金融指标
import time  # 本行作用: 引入 time 记录阶段耗时
from concurrent.futures import ProcessPoolExecutor, as_completed  # 本行作用: 引入进程池实现股票粒度并行
from utils.version import VERSION  # 本行作用: 引入版本号统一接口
from typing import Any, Dict, List, Optional, Tuple  # 本行作用: 引入类型提示便于阅读

import numpy as np  # 本行作用: 引入 numpy 进行矩阵运算
import pandas as pd  # 本行作用: 引入 pandas 处理时间序列数据
from data.calendar import align_data_to_calendar, build_trading_calendar  # 本行作用: 引入日历对齐函数
from engine.broker import (  # 本行作用: 引入撮合引擎
    BrokerConfig,
    BrokerEngine,
    LimitRuleConfig,
    PriceModelConfig,
    TradeOrder,
)
from engine.backtester_helpers import (  # 本行作用: 引入 Backtester 辅助函数
    build_position_config as _build_position_config,
    build_price_arrays as _build_price_arrays_impl,
    hash_data as _hash_data_impl,
    normalize_bool as _normalize_bool,
    position_curve_to_orders as _position_curve_to_orders_impl,
    ratio_below_lot_threshold as _ratio_below_lot_threshold_impl,
    record_slowest as _record_slowest,
    safe_int as _safe_int,
)
from engine.position import (  # 本行作用: 引入仓位管理逻辑
    PositionConfig,
    generate_position_curve,
)
from engine.pipeline import DataPipeline, IndicatorPipeline
from engine.rules import evaluate_rule  # 本行作用: 引入 DSL 规则评估
from strategies.base import strategy_registry  # 本行作用: 引入策略注册器
import strategies.builtin  # noqa: F401  # 本行作用: 导入内置策略以完成注册
from utils.timers import TimingManager  # 本行作用: 引入计时管理器


class Backtester:
    """函数作用+运行流程: 提供统一的回测执行入口，输出原始数据与绩效汇总供后续导出和制图使用"""

    def __init__(
        self,
        run_id: str,
        config: Dict[str, Any],
        logger,
        timers: TimingManager,
    ) -> None:
        self.run_id = run_id  # 本行作用: 保存 run_id
        self.config = config  # 本行作用: 保存参数配置
        self.logger = logger  # 本行作用: 记录运行日志
        self.timers = timers  # 本行作用: 记录阶段耗时
        self.parameter_snapshot = json.dumps(config, ensure_ascii=False, sort_keys=True)  # 本行作用: 序列化参数快照
        # 本行作用: 以下为回测中间结果缓存，便于导出/制图
        self.raw_data: Dict[str, pd.DataFrame] = {}
        self.panel_data: Dict[str, pd.DataFrame] = {}
        self.indicator_outputs: Dict[str, Dict[str, pd.Series]] = {}
        self.position_curves: Dict[str, pd.Series] = {}
        self.target_position_curves: Dict[str, pd.Series] = {}
        self.trade_details: Dict[str, pd.DataFrame] = {}
        self.equity_tables: Dict[str, pd.DataFrame] = {}
        self.gpu_state: Dict[str, Any] = {}
        self.summary: Dict[str, Any] = {}
        self.strategy_plot_indicators: List[str] = []
        self.data_pipeline = DataPipeline(config=config, run_id=run_id, logger=logger)
        self.indicator_pipeline = IndicatorPipeline(config=config, logger=logger)

    def run(self) -> Dict[str, Any]:
        """函数作用+运行流程: 串联全部回测阶段并返回完整结果字典"""
        self.logger.info("回测启动: run_id=%s version=%s", self.run_id, VERSION)
        self.logger.debug("参数快照=%s", self.parameter_snapshot)
        with self.timers.time_section("load_data", prefer_cuda=False):
            stocklist_df = self.data_pipeline.load_stocklist()
            universe = self.data_pipeline.select_universe(stocklist_df)
            raw_data = self.data_pipeline.fetch_market_data(universe)
            time_cfg = self.config.get("time_range", {})
            calendar = build_trading_calendar(raw_data, time_cfg.get("start"), time_cfg.get("end"), self.logger)
            aligned_data = align_data_to_calendar(raw_data, calendar, self.logger)
            for df in aligned_data.values():
                if "volume" not in df.columns:
                    if "vol" in df.columns:
                        df["volume"] = df["vol"]
                    else:
                        df["volume"] = np.nan
            panel_data = {ts: df.set_index("trade_date") for ts, df in aligned_data.items()}
            self.raw_data = aligned_data  # 本行作用: 保留 DataFrame（含 trade_date 列）用于撮合和导出
            self.panel_data = panel_data  # 本行作用: 保留以 trade_date 为索引的行情表用于指标和制图
        gpu_timing = str(self.config.get("gpu", {}).get("enabled", "true")).lower() == "true"
        with self.timers.time_section("indicator_calc", prefer_cuda=gpu_timing):
            self.logger.info("指标计算阶段开始，股票数=%s", len(panel_data))
            indicator_outputs, standardized, strategy_plots, gpu_state = self.indicator_pipeline.compute(panel_data)
            self.indicator_outputs = indicator_outputs
            self.strategy_plot_indicators = strategy_plots
            self.gpu_state = gpu_state
            sample_fields = next(iter(indicator_outputs.values())).keys() if indicator_outputs else "无"
            self.logger.info("指标计算完成，股票数=%s 字段示例=%s", len(indicator_outputs), sample_fields)
        with self.timers.time_section("signal_generation", prefer_cuda=False):
            self.logger.info("信号标准化完成，样本股票=%s", list(standardized.keys())[:3])
            strategy_signals = self._evaluate_strategies(standardized, panel_data)
            self.logger.info("策略评估完成，包含信号字段=%s", list(strategy_signals[next(iter(strategy_signals))].keys()) if strategy_signals else "无")
        with self.timers.time_section("position_target", prefer_cuda=False):
            position_curves = self._generate_positions(strategy_signals, panel_data)
            self.target_position_curves = position_curves
            self.logger.info("目标仓位生成完成，示例股票=%s", list(position_curves.keys())[:3])
        with self.timers.time_section("broker_execution", prefer_cuda=False):
            trade_events = self._simulate_broker(position_curves, self.panel_data, self.raw_data)
            self.trade_details = trade_events
            sample_ts = next(iter(trade_events)) if trade_events else None
            trade_count = len(trade_events[sample_ts]) if sample_ts and not trade_events[sample_ts].empty else 0
            self.logger.info("撮合执行完成，示例股票=%s 成交笔数=%s", sample_ts, trade_count)
        realized_positions, realized_equity_tables = self._derive_realized_positions(trade_events, panel_data)
        self.position_curves = realized_positions
        self.equity_tables = realized_equity_tables
        with self.timers.time_section("performance_aggregation", prefer_cuda=False):
            portfolio_summary, summary_df = self._summarize_performance(realized_equity_tables, trade_events)

        self.summary = {
            "run_id": self.run_id,
            "version": VERSION,
            "parameter_snapshot": self.parameter_snapshot,
            "timings": self.timers.export_summary(),
            "gpu_state": self.gpu_state,
            "total_return": portfolio_summary["total_return"],
            "annualized_return": portfolio_summary["annualized_return"],
            "sharpe": portfolio_summary["sharpe"],
            "max_drawdown": portfolio_summary["max_drawdown"],
            "calmar": portfolio_summary["calmar"],
            "data_hash": portfolio_summary["data_hash"],
            "summary_table": summary_df,
            "trade_details": self.trade_details,
            "equity_tables": self.equity_tables,
            "aligned_data": self.raw_data,
            "indicator_outputs": self.indicator_outputs,
            "position_curves": self.position_curves,
        }
        self.logger.info(
            "回测完成: run_id=%s 总收益=%.4f 年化=%.4f",
            self.run_id,
            self.summary["total_return"],
            self.summary["annualized_return"],
        )
        return self.summary

    # 指标计算阶段由 IndicatorPipeline 管理
    # 策略信号阶段 ---------------------------------------------------------
    def _evaluate_strategies(
        self,
        standardized_signals: Dict[str, Dict[str, pd.Series]],
        panel_data: Dict[str, pd.DataFrame],
    ) -> Dict[str, Dict[str, pd.Series]]:
        """函数作用+运行流程: 执行策略并结合 DSL 生成入场/出场及其他辅助信号"""
        strategy_cfg = self.config.get("strategy", {})
        prefer_rule_gpu = _normalize_bool(self.config.get("gpu", {}).get("prefer_rule_gpu"), default=False)
        dsl_rules = strategy_cfg.get("dsl_rules")
        if isinstance(dsl_rules, str):
            dsl_rules = {"entry": dsl_rules, "exit": f"!({dsl_rules})"}
        signals_output: Dict[str, Dict[str, pd.Series]] = {}
        for ts_code, signal_map in standardized_signals.items():
            strategy_name = strategy_cfg.get("name", "sma_cross")
            strategy_info = strategy_registry.get(strategy_name)
            strategy_params = strategy_cfg.get("params", {})
            strategy_output = strategy_info.executor(signal_map, strategy_params)
            signals_output[ts_code] = {
                "strategy_buy": strategy_output["buy_signal"],
                "strategy_sell": strategy_output["sell_signal"],
                "strategy_score": strategy_output.get("score"),
            }
            signals_output[ts_code].update(signal_map)
            holdings_placeholder = pd.Series(0.0, index=panel_data[ts_code].index)
            entry_rule = dsl_rules.get("entry") if dsl_rules else "strategy_buy"
            exit_rule = dsl_rules.get("exit") if dsl_rules else "strategy_sell"
            merged_signals = signal_map | signals_output[ts_code]
            entry_series, entry_stats, entry_gpu = evaluate_rule(entry_rule, merged_signals, holdings_placeholder, prefer_gpu=prefer_rule_gpu)
            exit_series, exit_stats, exit_gpu = evaluate_rule(exit_rule, merged_signals, holdings_placeholder, prefer_gpu=prefer_rule_gpu)
            self.logger.info(
                "规则评估: 股票=%s 入场命中率=%s GPU=%s 出场命中率=%s GPU=%s",
                ts_code,
                entry_stats,
                entry_gpu,
                exit_stats,
                exit_gpu,
            )
            signals_output[ts_code]["entry"] = entry_series
            signals_output[ts_code]["exit"] = exit_series
        return signals_output

    # 仓位管理阶段 ---------------------------------------------------------
    def _generate_positions(
        self,
        strategy_signals: Dict[str, Dict[str, pd.Series]],
        panel_data: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.Series]:
        """函数作用+运行流程: 根据策略信号和风控参数计算目标仓位曲线"""
        pos_cfg = self.config.get("position_control", {})
        risk_cfg = self.config.get("risk_control", {})
        total_symbols = len(strategy_signals)
        profiling_cfg = self.config.get("profiling", {})
        warn_threshold = float(profiling_cfg.get("position_warn_seconds", 3.0))
        if total_symbols == 0:
            self.logger.warning("目标仓位生成阶段未收到任何策略信号，直接返回空结果")
            return {}
        stage_start = time.perf_counter()
        progress_interval = max(1, total_symbols // 10) if total_symbols >= 10 else 1
        ordered_symbols = list(strategy_signals.keys())
        slowest: List[Tuple[str, float]] = []
        mode = str(pos_cfg.get("mode", "fixed_ratio")).lower()

        if mode == "ma20_cci_state":
            position_curves: Dict[str, pd.Series] = {}
            for idx, ts_code in enumerate(ordered_symbols, start=1):
                stock_start = time.perf_counter()
                curve = self._generate_ma20_cci_state_position(
                    signals=strategy_signals[ts_code],
                    price_frame=panel_data[ts_code],
                    pos_cfg=pos_cfg,
                )
                position_curves[ts_code] = curve
                elapsed = time.perf_counter() - stock_start
                slowest = _record_slowest(slowest, ts_code, elapsed)
                should_log_progress = (idx % progress_interval == 0) or (elapsed >= warn_threshold)
                if should_log_progress:
                    avg_elapsed = (time.perf_counter() - stage_start) / idx
                    self.logger.info(
                        "目标仓位生成进度: %s/%s 平均=%.3fs/股 当前=%s(%.3fs)",
                        idx,
                        total_symbols,
                        avg_elapsed,
                        ts_code,
                        elapsed,
                    )
            total_elapsed = time.perf_counter() - stage_start
            avg_total = total_elapsed / max(total_symbols, 1)
            slow_summary = ", ".join(f"{code}:{duration:.3f}s" for code, duration in slowest) or "无"
            self.logger.info(
                "目标仓位生成耗时统计: 股票数=%s 总计=%.2fs 平均=%.4fs/股 最慢=%s",
                total_symbols,
                total_elapsed,
                avg_total,
                slow_summary,
            )
            return position_curves

        worker_count = _safe_int(profiling_cfg.get("position_workers"), default=0)
        use_parallel = worker_count > 1 and total_symbols > 1
        rule_based_mode = str(pos_cfg.get("mode", "fixed_ratio")).lower() == "rule_based"
        base_config = pos_cfg if rule_based_mode else _build_position_config(pos_cfg, risk_cfg)
        worker_fn = _position_worker_rule_based if rule_based_mode else _position_worker_standard

        position_curves: Dict[str, pd.Series] = {}

        if use_parallel:
            payloads = [
                (ts_code, strategy_signals[ts_code], panel_data[ts_code], base_config)
                for ts_code in ordered_symbols
            ]
            futures = []
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                for payload in payloads:
                    futures.append(executor.submit(worker_fn, payload))
                completed = 0
                results_cache: Dict[str, pd.Series] = {}
                for future in as_completed(futures):
                    ts_code, curve, elapsed = future.result()
                    results_cache[ts_code] = curve
                    completed += 1
                    slowest = _record_slowest(slowest, ts_code, elapsed)
                    should_log_progress = (completed % progress_interval == 0) or (elapsed >= warn_threshold)
                    if should_log_progress:
                        avg_elapsed = (time.perf_counter() - stage_start) / completed
                        self.logger.info(
                            "目标仓位生成进度: %s/%s 平均=%.3fs/股 当前=%s(%.3fs)",
                            completed,
                            total_symbols,
                            avg_elapsed,
                            ts_code,
                            elapsed,
                        )
            for ts_code in ordered_symbols:
                position_curves[ts_code] = results_cache[ts_code]
        else:
            for idx, ts_code in enumerate(ordered_symbols, start=1):
                payload = (ts_code, strategy_signals[ts_code], panel_data[ts_code], base_config)
                _, curve, elapsed = worker_fn(payload)
                position_curves[ts_code] = curve
                slowest = _record_slowest(slowest, ts_code, elapsed)
                should_log_progress = (idx % progress_interval == 0) or (elapsed >= warn_threshold)
                if should_log_progress:
                    avg_elapsed = (time.perf_counter() - stage_start) / idx
                    self.logger.info(
                        "目标仓位生成进度: %s/%s 平均=%.3fs/股 当前=%s(%.3fs)",
                        idx,
                        total_symbols,
                        avg_elapsed,
                        ts_code,
                        elapsed,
                    )
        total_elapsed = time.perf_counter() - stage_start
        avg_total = total_elapsed / max(total_symbols, 1)
        slow_summary = ", ".join(f"{code}:{duration:.3f}s" for code, duration in slowest) or "无"
        self.logger.info(
            "目标仓位生成耗时统计: 股票数=%s 总计=%.2fs 平均=%.4fs/股 最慢=%s",
            total_symbols,
            total_elapsed,
            avg_total,
            slow_summary,
        )
        return position_curves

    @staticmethod
    def _generate_rule_based_position(
        signals: Dict[str, pd.Series],
        price_frame: pd.DataFrame,
        pos_cfg: Dict[str, Any],
    ) -> pd.Series:
        """根据配置的阶梯买卖规则生成仓位"""
        rb_cfg = pos_cfg.get("rule_based", {})
        if not rb_cfg:
            raise ValueError("rule_based 模式需要在 position_control.rule_based 中提供详细参数")
        ma_key = rb_cfg.get("ma_indicator_key", "SMA")
        cci_key = rb_cfg.get("cci_indicator_key", "CCI.value")
        ma_series = signals.get(ma_key)
        cci_series = signals.get(cci_key)
        if ma_series is None or cci_series is None:
            raise ValueError(
                f"缺少 rule_based 所需指标: {ma_key} 或 {cci_key}，请确保指标已在 indicator_params 中配置"
            )
        price_series = price_frame["close"]
        index = price_series.index
        ma_series = ma_series.reindex(index)
        cci_series = cci_series.reindex(index)

        max_position = float(pos_cfg.get("base_value", 1.0))
        if max_position <= 0:
            max_position = 1.0

        buy_price_ratio = float(rb_cfg.get("buy_price_ratio", 0.3))
        buy_cci_ratio = float(rb_cfg.get("buy_cci_ratio", 0.5))
        sell_price_ratio = float(rb_cfg.get("sell_price_ratio", 0.4))
        sell_cci_ratio = float(rb_cfg.get("sell_cci_ratio", 0.5))
        cci_upper = float(rb_cfg.get("cci_upper", 100))
        cci_lower = float(rb_cfg.get("cci_lower", -100))

        current_position = 0.0
        target_values: List[float] = []
        for ts in index:
            price_val = price_series.loc[ts]
            ma_val = ma_series.loc[ts]
            cci_val = cci_series.loc[ts]
            if pd.isna(price_val) or pd.isna(ma_val) or pd.isna(cci_val):
                target_values.append(current_position)
                continue

            price_above = price_val > ma_val
            price_below = price_val < ma_val
            cci_high = cci_val > cci_upper
            cci_low = cci_val < cci_lower

            new_position = current_position

            if price_below and cci_low:
                new_position = 0.0
            else:
                if price_below:
                    new_position = max(0.0, new_position * (1.0 - sell_price_ratio))
                if cci_low:
                    new_position = max(0.0, new_position * (1.0 - sell_cci_ratio))

                if price_above and cci_high:
                    new_position = max_position
                else:
                    if price_above:
                        remaining = max_position - new_position
                        new_position += remaining * buy_price_ratio
                    if cci_high:
                        remaining = max_position - new_position
                        new_position += remaining * buy_cci_ratio

            new_position = float(np.clip(new_position, 0.0, max_position))
            current_position = new_position
            target_values.append(new_position)

        return pd.Series(target_values, index=index, name="target_position")

    def _generate_ma20_cci_state_position(
        self,
        signals: Dict[str, pd.Series],
        price_frame: pd.DataFrame,
        pos_cfg: Dict[str, Any],
    ) -> pd.Series:
        """根据 MA20/CCI 状态机生成 0/20/80/100% 仓位"""
        state_cfg = pos_cfg.get("state_machine", {})
        ma_key = state_cfg.get("ma_indicator_key", "SMA")
        cci_key = state_cfg.get("cci_indicator_key", "CCI.value")
        ma_series = signals.get(ma_key)
        cci_series = signals.get(cci_key)
        if ma_series is None or cci_series is None:
            raise ValueError(
                f"缺少 state_machine 所需指标: {ma_key} 或 {cci_key}, 请检查 indicator_params"
            )
        close_series = price_frame["close"]
        index = close_series.index
        ma_series = ma_series.reindex(index).ffill()
        cci_series = cci_series.reindex(index).ffill()
        price_values = close_series.to_numpy(dtype=float, copy=False)
        ma_values = ma_series.to_numpy(dtype=float, copy=False)
        cci_values = cci_series.to_numpy(dtype=float, copy=False)
        n_points = len(index)

        ma_portion = float(state_cfg.get("ma_portion", 0.2))
        cci_portion = float(state_cfg.get("cci_portion", 0.8))
        full_portion = min(1.0, max(0.0, ma_portion + cci_portion))
        ma_portion = max(0.0, min(ma_portion, 1.0))
        cci_portion = max(0.0, min(cci_portion, 1.0))
        state_ratio = {
            0: 0.0,
            1: ma_portion,
            2: cci_portion,
            3: full_portion,
        }

        high_level = float(state_cfg.get("cci_high_level", 100.0))
        extreme_low = float(state_cfg.get("cci_low_level", -100.0))
        mid_floor = float(state_cfg.get("cci_mid_floor", -99.0))

        ratios = np.zeros(n_points, dtype=float)
        reason_map: Dict[pd.Timestamp, str] = {}
        state = 0
        prev_price = prev_ma = prev_cci = np.nan

        for idx in range(n_points):
            price = price_values[idx]
            ma_val = ma_values[idx]
            cci_val = cci_values[idx]

            price_valid = not np.isnan(price) and not np.isnan(ma_val)
            ma_above = price_valid and price > ma_val
            ma_below = price_valid and price < ma_val
            prev_valid = not np.isnan(prev_price) and not np.isnan(prev_ma)
            prev_ma_above = prev_valid and prev_price > prev_ma
            prev_ma_below = prev_valid and prev_price < prev_ma
            ma_cross_up = ma_above and (not prev_ma_above)
            ma_cross_down = ma_below and (not prev_ma_below)

            cci_high = not np.isnan(cci_val) and cci_val >= high_level
            cci_low = not np.isnan(cci_val) and cci_val < extreme_low
            cci_mid = not np.isnan(cci_val) and (cci_val < high_level) and (cci_val >= mid_floor)
            prev_cci_high = not np.isnan(prev_cci) and prev_cci >= high_level
            prev_cci_low = not np.isnan(prev_cci) and prev_cci < extreme_low
            cci_cross_high = cci_high and (not prev_cci_high)
            cci_cross_mid_down = (not np.isnan(cci_val) and cci_val < high_level) and prev_cci_high
            cci_cross_low_up = (not cci_low) and prev_cci_low
            cci_cross_low_down = cci_low and (not prev_cci_low)

            prev_state = state
            transition_reason = ""

            if state == 0:
                if ma_cross_up and cci_mid:
                    state = 1
                    transition_reason = "SMA_entry"
                elif cci_cross_high and not ma_above:
                    state = 2
                    transition_reason = "CCI_entry"
                elif ma_above and cci_high and (ma_cross_up or cci_cross_high):
                    state = 3
                    transition_reason = "SMA+CCI_entry"
                elif cci_cross_low_up:
                    state = 2
                    transition_reason = "CCI_rebound_entry"
            elif state == 1:
                if ma_cross_down:
                    state = 0
                    transition_reason = "SMA_exit"
                elif cci_cross_high:
                    state = 3
                    transition_reason = "CCI_add"
            elif state == 2:
                if cci_cross_mid_down or cci_cross_low_down:
                    state = 0
                    transition_reason = "CCI_exit"
                elif ma_cross_up:
                    state = 3
                    transition_reason = "SMA_add"
            elif state == 3:
                if (ma_cross_down and cci_low) or (ma_cross_down and cci_cross_mid_down):
                    state = 0
                    transition_reason = "SMA+CCI_exit"
                elif cci_low and not ma_above:
                    state = 0
                    transition_reason = "CCI_exit"
                elif cci_low and ma_above:
                    state = 1
                    transition_reason = "CCI_drop_to_20"
                elif cci_cross_mid_down:
                    state = 1
                    transition_reason = "CCI_drop_to_20"
                elif ma_cross_down:
                    state = 2
                    transition_reason = "SMA_drop_to_80"

            ratios[idx] = state_ratio.get(state, 0.0)
            if state != prev_state and transition_reason:
                reason_map[index[idx]] = transition_reason
            prev_price = price
            prev_ma = ma_val
            prev_cci = cci_val

        series = pd.Series(ratios, index=index, name="target_position")
        series.attrs["reasons"] = reason_map
        return series

    # 撮合执行阶段 ---------------------------------------------------------
    def _simulate_broker(
        self,
        position_curves: Dict[str, pd.Series],
        panel_data: Dict[str, pd.DataFrame],
        raw_data: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        """函数作用+运行流程: 将仓位曲线转换为订单并调用券商引擎生成成交"""
        stage_start = time.perf_counter()
        broker_cfg_raw = self.config.get("broker", {})
        price_cfg = self.config.get("price_model", {})
        limit_cfg = broker_cfg_raw.get("limit_rule", {})
        lot_value = broker_cfg_raw.get("lot_size", 100)
        try:
            lot_value = int(lot_value)
        except (TypeError, ValueError):
            lot_value = 100
        if lot_value <= 0:
            lot_value = 1
        order_lag = _safe_int(broker_cfg_raw.get("order_execution_lag"), default=0)
        if order_lag < 0:
            order_lag = 0
        broker_config = BrokerConfig(
            capital_per_stock=float(self.config.get("position_control", {}).get("per_stock_capital", 1_000_000.0)),
            price=PriceModelConfig(
                price_model=price_cfg.get("model", "close"),
                slippage_bps=float(price_cfg.get("slippage_bps", 0.0)),
                fee_bps=float(price_cfg.get("fee_bps", 0.0)),
                min_commission=float(price_cfg.get("min_commission", 0.0)),
                stamp_duty_bps=float(price_cfg.get("stamp_duty_bps", 0.0)),
            ),
            limit=LimitRuleConfig(
                rule=limit_cfg.get("rule", self.config.get("limit_rule", {}).get("rule", "auto")),
                check_mode=limit_cfg.get("check_mode", "close"),
                carry_forward_days=int(limit_cfg.get("carry_forward_days", 2)),
            ),
            t_plus_one=str(self.config.get("matching", {}).get("t_plus_one", "true")).lower() != "false",
            lot_size=lot_value,
            order_lag_days=order_lag,
        )
        empty_columns = [
            "trade_date",
            "ts_code",
            "side",
            "quantity",
            "price",
            "notional",
            "fee",
            "stamp_duty",
            "slippage",
            "defer_note",
        ]
        trade_results: Dict[str, pd.DataFrame] = {ts_code: pd.DataFrame(columns=empty_columns) for ts_code in position_curves}
        all_orders: List[TradeOrder] = []
        progress_interval = max(1, len(position_curves) // 10) if position_curves else 1
        profiling_cfg = self.config.get("profiling", {})
        order_workers = _safe_int(profiling_cfg.get("matching_workers"), default=0)
        use_parallel = order_workers > 1 and len(position_curves) > 1
        ordered_symbols = list(position_curves.keys())

        if use_parallel:
            payloads = [
                (ts_code, position_curves[ts_code], panel_data.get(ts_code), broker_config)
                for ts_code in ordered_symbols
            ]
            orders_cache: Dict[str, List[TradeOrder]] = {}
            order_count = 0
            with ProcessPoolExecutor(max_workers=order_workers) as executor:
                futures = [executor.submit(_order_builder_worker, payload) for payload in payloads]
                processed = 0
                for future in as_completed(futures):
                    ts_code, orders, _ = future.result()
                    orders_cache[ts_code] = orders
                    order_count += len(orders)
                    processed += 1
                    if processed % progress_interval == 0:
                        elapsed = time.perf_counter() - stage_start
                        self.logger.info(
                            "撮合准备进度: %s/%s 订单累计=%s 用时=%.2fs",
                            processed,
                            len(position_curves),
                            order_count,
                            elapsed,
                        )
            for ts_code in ordered_symbols:
                all_orders.extend(orders_cache.get(ts_code, []))
        else:
            for idx, (ts_code, position_curve) in enumerate(position_curves.items(), start=1):
                price_frame = panel_data.get(ts_code)
                price_arrays = self._build_price_arrays(price_frame, position_curve.index)
                orders = self._position_curve_to_orders(position_curve, ts_code, broker_config, price_arrays)
                all_orders.extend(orders)
                if idx % progress_interval == 0:
                    elapsed = time.perf_counter() - stage_start
                    self.logger.info(
                        "撮合准备进度: %s/%s 订单累计=%s 用时=%.2fs",
                        idx,
                        len(position_curves),
                        len(all_orders),
                        elapsed,
                    )
        build_elapsed = time.perf_counter() - stage_start
        self.logger.info(
            "撮合输入准备完成: 股票=%s 订单数=%s 耗时=%.2fs",
            len(position_curves),
            len(all_orders),
            build_elapsed,
        )
        if not all_orders:
            total_elapsed = time.perf_counter() - stage_start
            self.logger.info(
                "撮合阶段跳过: 无需下单 股票数=%s 总耗时=%.2fs",
                len(position_curves),
                total_elapsed,
            )
            return trade_results
        broker_workers = _safe_int(profiling_cfg.get("broker_workers"), default=0)
        broker = None
        trade_df: pd.DataFrame
        process_start = time.perf_counter()
        if broker_workers > 1 and len(all_orders) > 1:
            grouped_orders: Dict[str, List[TradeOrder]] = {}
            for order in all_orders:
                grouped_orders.setdefault(order.ts_code, []).append(order)
            payloads: List[Tuple[str, List[TradeOrder], BrokerConfig, pd.DataFrame]] = []
            for ts_code, stock_orders in grouped_orders.items():
                market_frame = raw_data.get(ts_code)
                if market_frame is None or not stock_orders:
                    continue
                stock_orders.sort(key=lambda o: o.trade_date)
                payloads.append((ts_code, stock_orders, broker_config, market_frame))
            trade_frames: List[pd.DataFrame] = []
            with ProcessPoolExecutor(max_workers=broker_workers) as executor:
                futures = [executor.submit(_broker_worker_execute, payload) for payload in payloads]
                for future in as_completed(futures):
                    ts_code, df = future.result()
                    if not df.empty:
                        trade_results[ts_code] = df
                        trade_frames.append(df)
            trade_df = (
                pd.concat(trade_frames, ignore_index=True)
                if trade_frames
                else pd.DataFrame(columns=empty_columns)
            )
            if not trade_df.empty:
                trade_df.sort_values(["trade_date", "ts_code"], inplace=True)
        else:
            broker = BrokerEngine(broker_config, raw_data)
            trade_df = broker.process_orders(all_orders)
            if not trade_df.empty:
                grouped = trade_df.groupby("ts_code")
                for ts_code, df in grouped:
                    trade_results[ts_code] = df
        process_elapsed = time.perf_counter() - process_start
        self.logger.info(
            "撮合引擎执行完成: 订单数=%s 成交笔数=%s 耗时=%.2fs",
            len(all_orders),
            len(trade_df),
            process_elapsed,
        )
        if trade_df.empty:
            total_elapsed = time.perf_counter() - stage_start
            self.logger.info("撮合阶段完成: 无成交记录 总耗时=%.2fs", total_elapsed)
            return trade_results
        assign_start = time.perf_counter()
        if broker is None:
            assign_elapsed = 0.0
        else:
            grouped = trade_df.groupby("ts_code")
            for ts_code, df in grouped:
                trade_results[ts_code] = df
            assign_elapsed = time.perf_counter() - assign_start
        total_elapsed = time.perf_counter() - stage_start
        self.logger.info(
            "撮合阶段耗时统计: 分发耗时=%.2fs 总计=%.2fs",
            assign_elapsed,
            total_elapsed,
        )
        return trade_results

    def _derive_realized_positions(
        self,
        trade_events: Dict[str, pd.DataFrame],
        panel_data: Dict[str, pd.DataFrame],
    ) -> Tuple[Dict[str, pd.Series], Dict[str, pd.DataFrame]]:
        """函数作用+运行流程: 结合成交记录推导真实仓位、现金与权益曲线"""
        stage_start = time.perf_counter()
        capital = float(self.config.get("position_control", {}).get("per_stock_capital", 1_000_000.0))
        if capital <= 0:
            capital = 1_000_000.0
        realized_positions: Dict[str, pd.Series] = {}
        equity_tables: Dict[str, pd.DataFrame] = {}
        total_symbols = len(panel_data)
        profiling_cfg = self.config.get("profiling", {})
        warn_threshold = float(profiling_cfg.get("equity_rebuild_warn_seconds", 5.0))
        if total_symbols == 0:
            self.logger.warning("权益重建阶段缺少行情数据，跳过重建")
            return realized_positions, equity_tables
        progress_interval = max(1, total_symbols // 10) if total_symbols >= 10 else 1
        slowest: List[Tuple[str, float]] = []

        for idx, (ts_code, frame) in enumerate(panel_data.items(), start=1):
            stock_start = time.perf_counter()
            index = frame.index
            price_series = frame["close"].astype(float).ffill().bfill()
            price_values = price_series.to_numpy(dtype=float, copy=False)
            trades = trade_events.get(ts_code, pd.DataFrame())
            if not trades.empty:
                trade_work = trades.copy()
                trade_dates = pd.to_datetime(trade_work["trade_date"], utc=True, errors="coerce")
                target_tz = index.tz
                if target_tz is None:
                    trade_dates = trade_dates.dt.tz_convert(None)
                else:
                    trade_dates = trade_dates.dt.tz_convert(target_tz)
                trade_work["trade_date"] = trade_dates
                trade_work = trade_work.dropna(subset=["trade_date"])
                trade_work["side"] = trade_work["side"].str.lower().fillna("buy")
                share_delta = np.where(trade_work["side"] == "buy", trade_work["quantity"], -trade_work["quantity"])
                total_fee = trade_work[["fee", "stamp_duty", "slippage"]].sum(axis=1)
                cash_delta = np.where(
                    trade_work["side"] == "buy",
                    -(trade_work["notional"] + total_fee),
                    trade_work["notional"] - total_fee,
                )
                trade_work["share_delta"] = share_delta
                trade_work["cash_delta"] = cash_delta
                grouped = (
                    trade_work.groupby("trade_date")[["share_delta", "cash_delta"]]
                    .sum()
                    .reindex(index, fill_value=0.0)
                )
                share_changes = grouped["share_delta"].to_numpy(dtype=float, copy=False)
                cash_changes = grouped["cash_delta"].to_numpy(dtype=float, copy=False)
            else:
                share_changes = np.zeros(len(index), dtype=float)
                cash_changes = np.zeros(len(index), dtype=float)
            n_points = len(index)
            shares = np.zeros(n_points, dtype=float)
            cash = np.zeros(n_points, dtype=float)
            equity = np.zeros(n_points, dtype=float)
            ratio = np.zeros(n_points, dtype=float)
            exposure = np.zeros(n_points, dtype=float)
            daily_return = np.zeros(n_points, dtype=float)
            pnl_abs = np.zeros(n_points, dtype=float)
            current_shares = 0.0
            current_cash = capital
            prev_equity = capital
            prev_ratio = 0.0
            for pos in range(n_points):
                current_shares = max(0.0, current_shares + share_changes[pos])
                current_cash = max(0.0, current_cash + cash_changes[pos])
                holdings = current_shares * price_values[pos]
                current_equity = current_cash + holdings
                if capital > 0:
                    current_ratio = float(max(0.0, min(1.0, holdings / capital)))
                else:
                    current_ratio = 0.0
                shares[pos] = current_shares
                cash[pos] = current_cash
                equity[pos] = current_equity
                ratio[pos] = current_ratio
                exposure[pos] = prev_ratio
                if prev_equity > 0:
                    daily_return[pos] = (current_equity / prev_equity) - 1
                    pnl_abs[pos] = current_equity - prev_equity
                else:
                    daily_return[pos] = 0.0
                    pnl_abs[pos] = 0.0
                prev_equity = current_equity
                prev_ratio = current_ratio
            realized_positions[ts_code] = pd.Series(ratio, index=index, name="target_position")
            equity_tables[ts_code] = pd.DataFrame(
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
            elapsed = time.perf_counter() - stock_start
            slowest.append((ts_code, elapsed))
            slowest.sort(key=lambda item: item[1], reverse=True)
            if len(slowest) > 5:
                slowest.pop()
            if (idx % progress_interval == 0) or (elapsed >= warn_threshold):
                avg_elapsed = (time.perf_counter() - stage_start) / idx
                self.logger.info(
                    "权益重建进度: %s/%s 平均=%.3fs/股 当前=%s(%.3fs)",
                    idx,
                    total_symbols,
                    avg_elapsed,
                    ts_code,
                    elapsed,
                )
        total_elapsed = time.perf_counter() - stage_start
        avg_total = total_elapsed / max(total_symbols, 1)
        slow_summary = ", ".join(f"{code}:{duration:.3f}s" for code, duration in slowest) or "无"
        self.logger.info(
            "权益重建耗时统计: 股票数=%s 总计=%.2fs 平均=%.4fs/股 最慢=%s",
            total_symbols,
            total_elapsed,
            avg_total,
            slow_summary,
        )
        return realized_positions, equity_tables

    # 权益汇总阶段 ---------------------------------------------------------
    def _build_equity_tables(
        self,
        position_curves: Dict[str, pd.Series],
        panel_data: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        """函数作用+运行流程: 根据仓位与价格计算逐股权益、收益"""
        capital = float(self.config.get("position_control", {}).get("per_stock_capital", 1_000_000.0))
        equity_tables: Dict[str, pd.DataFrame] = {}
        for ts_code, position_curve in position_curves.items():
            frame = panel_data[ts_code]
            close = frame["close"]
            target = position_curve.reindex(close.index).ffill().fillna(0.0)
            exposure = target.shift(1).fillna(0.0)
            daily_return = close.pct_change().fillna(0.0)
            pnl_ratio = exposure * daily_return
            pnl_abs = pnl_ratio * capital
            equity = (1 + pnl_ratio).cumprod() * capital
            table = pd.DataFrame(
                {
                    "equity": equity,
                    "position": target,
                    "exposure": exposure,
                    "daily_return": pnl_ratio,
                    "pnl_abs": pnl_abs,
                },
                index=close.index,
            )
            equity_tables[ts_code] = table
        return equity_tables

    def _summarize_performance(
        self,
        equity_tables: Dict[str, pd.DataFrame],
        trade_events: Dict[str, pd.DataFrame],
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """函数作用+运行流程: 统计组合与逐股绩效指标"""
        stage_start = time.perf_counter()
        summary_rows: List[Dict[str, Any]] = []
        combined_equity = None
        total_symbols = len(equity_tables)
        profiling_cfg = self.config.get("profiling", {})
        warn_threshold = float(profiling_cfg.get("performance_summary_warn_seconds", 2.0))
        progress_interval = max(1, total_symbols // 10) if total_symbols >= 10 else 1
        slowest: List[Tuple[str, float]] = []

        for idx, (ts_code, table) in enumerate(equity_tables.items(), start=1):
            stock_start = time.perf_counter()
            equity = table["equity"]
            daily_return = table["daily_return"]
            combined_equity = equity if combined_equity is None else combined_equity.add(equity, fill_value=0.0)
            total_return = equity.iloc[-1] / equity.iloc[0] - 1 if len(equity) > 1 else 0.0
            annualized_return = (1 + total_return) ** (252 / max(len(equity), 1)) - 1 if len(equity) > 1 else 0.0
            volatility = daily_return.std()
            sharpe = (daily_return.mean() / volatility * math.sqrt(252)) if volatility and volatility > 0 else 0.0
            cummax = equity.cummax()
            drawdown_series = equity / cummax - 1
            max_drawdown = drawdown_series.min() if not drawdown_series.empty else 0.0
            calmar = (annualized_return / abs(max_drawdown)) if max_drawdown < 0 else 0.0
            winning = (daily_return > 0).sum()
            active_days = (daily_return != 0).sum()
            win_rate = winning / active_days if active_days > 0 else 0.0
            trades_df = trade_events.get(ts_code, pd.DataFrame())
            if not trades_df.empty and "quantity" in trades_df.columns:
                trade_count = int((trades_df["quantity"] > 0).sum())
            else:
                trade_count = 0
            summary_rows.append(
                {
                    "ts_code": ts_code,
                    "total_return": total_return,
                    "annualized_return": annualized_return,
                    "win_rate": win_rate,
                    "max_drawdown": max_drawdown,
                    "sharpe": sharpe,
                    "calmar": calmar,
                    "trade_count": trade_count,
                }
            )
            elapsed = time.perf_counter() - stock_start
            slowest.append((ts_code, elapsed))
            slowest.sort(key=lambda item: item[1], reverse=True)
            if len(slowest) > 5:
                slowest.pop()
            if (idx % progress_interval == 0) or (elapsed >= warn_threshold):
                avg_elapsed = (time.perf_counter() - stage_start) / idx
                self.logger.info(
                    "绩效汇总进度: %s/%s 平均=%.3fs/股 当前=%s(%.3fs)",
                    idx,
                    total_symbols,
                    avg_elapsed,
                    ts_code,
                    elapsed,
                )
        summary_df = pd.DataFrame(summary_rows)
        if not summary_df.empty:
            summary_df.sort_values("total_return", ascending=False, inplace=True)
            summary_df["rank"] = range(1, len(summary_df) + 1)
        if combined_equity is not None and not combined_equity.empty:
            total_return = combined_equity.iloc[-1] / combined_equity.iloc[0] - 1 if len(combined_equity) > 1 else 0.0
            annualized_return = (1 + total_return) ** (252 / max(len(combined_equity), 1)) - 1 if len(combined_equity) > 1 else 0.0
            portfolio_returns = combined_equity.pct_change().fillna(0.0)
            volatility = portfolio_returns.std()
            sharpe = (portfolio_returns.mean() / volatility * math.sqrt(252)) if volatility and volatility > 0 else 0.0
            cummax = combined_equity.cummax()
            drawdown_series = combined_equity / cummax - 1
            max_drawdown = drawdown_series.min() if not drawdown_series.empty else 0.0
            calmar = (annualized_return / abs(max_drawdown)) if max_drawdown < 0 else 0.0
        else:
            total_return = annualized_return = sharpe = max_drawdown = calmar = 0.0
        data_hash = self._hash_data({ts: table["equity"] for ts, table in equity_tables.items()})
        portfolio_summary = {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "sharpe": sharpe,
            "max_drawdown": max_drawdown,
            "calmar": calmar,
            "data_hash": data_hash,
        }
        total_elapsed = time.perf_counter() - stage_start
        avg_total = total_elapsed / max(total_symbols, 1)
        slow_summary = ", ".join(f"{code}:{duration:.3f}s" for code, duration in slowest) or "无"
        self.logger.info(
            "绩效汇总耗时统计: 股票数=%s 总计=%.2fs 平均=%.4fs/股 最慢=%s",
            total_symbols,
            total_elapsed,
            avg_total,
            slow_summary,
        )
        return portfolio_summary, summary_df

    # 工具函数 -------------------------------------------------------------
    @staticmethod
    def _position_curve_to_orders(
        position_curve: pd.Series,
        ts_code: str,
        broker_config: BrokerConfig,
        price_arrays: Dict[str, np.ndarray],
    ) -> List[TradeOrder]:
        """函数作用+运行流程: 将目标仓位曲线转换为买卖指令列表"""
        return _position_curve_to_orders_impl(position_curve, ts_code, broker_config, price_arrays)

    @staticmethod
    def _build_price_arrays(frame: Optional[pd.DataFrame], target_index: pd.Index) -> Dict[str, np.ndarray]:
        """函数作用+运行流程: 预构建价格字段的 numpy 数组以便快速访问"""
        return _build_price_arrays_impl(frame, target_index)

    @staticmethod
    def _ratio_below_lot_threshold(
        delta_ratio: float,
        idx: int,
        price_arrays: Dict[str, np.ndarray],
        broker_config: BrokerConfig,
    ) -> bool:
        """函数作用+运行流程: 判断理论下单数量是否小于最小交易单位"""
        return _ratio_below_lot_threshold_impl(delta_ratio, idx, price_arrays, broker_config)

    @staticmethod
    def _hash_data(equity_curves: Dict[str, pd.Series]) -> str:
        """函数作用+运行流程: 计算权益曲线的 SHA256 哈希"""
        return _hash_data_impl(equity_curves)


def _position_worker_rule_based(payload: Tuple[str, Dict[str, pd.Series], pd.DataFrame, Dict[str, Any]]) -> Tuple[str, pd.Series, float]:
    """进程池任务: 生成 rule_based 仓位"""
    ts_code, signals, price_frame, pos_cfg = payload
    start = time.perf_counter()
    position_curve = Backtester._generate_rule_based_position(signals, price_frame, pos_cfg)
    elapsed = time.perf_counter() - start
    return ts_code, position_curve, elapsed


def _position_worker_standard(
    payload: Tuple[str, Dict[str, pd.Series], pd.DataFrame, PositionConfig]
) -> Tuple[str, pd.Series, float]:
    """进程池任务: 生成普通仓位"""
    ts_code, signals, price_frame, position_config = payload
    start = time.perf_counter()
    triggers = {
        "entry": signals["entry"],
        "exit": signals["exit"],
        "pyramid_add": signals.get("strategy_buy", signals["entry"]),
        "pyramid_reduce": signals.get("strategy_sell", signals["exit"]),
    }
    atr_series = signals.get("ATR.value", pd.Series(np.nan, index=price_frame.index))
    price_series = price_frame["close"]
    position_curve = generate_position_curve(triggers, price_series, atr_series, position_config)
    elapsed = time.perf_counter() - start
    return ts_code, position_curve, elapsed


def _order_builder_worker(
    payload: Tuple[str, pd.Series, Optional[pd.DataFrame], BrokerConfig]
) -> Tuple[str, List[TradeOrder], float]:
    """进程池任务: 将仓位曲线转换为订单"""
    ts_code, position_curve, price_frame, broker_config = payload
    start = time.perf_counter()
    price_arrays = Backtester._build_price_arrays(price_frame, position_curve.index)
    orders = Backtester._position_curve_to_orders(position_curve, ts_code, broker_config, price_arrays)
    elapsed = time.perf_counter() - start
    return ts_code, orders, elapsed


def _broker_worker_execute(
    payload: Tuple[str, List[TradeOrder], BrokerConfig, pd.DataFrame]
) -> Tuple[str, pd.DataFrame]:
    """进程池任务: 针对单支股票执行撮合引擎"""
    ts_code, stock_orders, broker_config, market_frame = payload
    broker = BrokerEngine(broker_config, {ts_code: market_frame})
    result = broker.process_orders(list(stock_orders))
    return ts_code, result
