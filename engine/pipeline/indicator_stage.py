"""指标计算阶段：封装 GPU/CPU 指标合成与策略辅助指标"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

try:
    import cupy as cp  # type: ignore
except Exception:  # pragma: no cover - 若未安装 CuPy 则退回 None
    cp = None  # type: ignore

from engine.rules import LAGGED_SYMBOL_PATTERN, tokenize
from engine.signals import standardize_signals
from gpu.context import GPUContextManager
from gpu.indicators_gpu import CUPY_AVAILABLE, CUPY_INIT_ERROR, GPUIndicatorEngine
from indicators.indicators_cpu import CPUIndicatorEngine


class IndicatorPipeline:
    """聚合 GPU/CPU 指标计算、附加指标、策略 DSL 需要的信号"""

    def __init__(self, config, logger: logging.Logger) -> None:
        self.config = config
        self.logger = logger
        self.gpu_state: Dict[str, Any] = {}
        self.strategy_plot_indicators: List[str] = []
        self._indicator_plan: Dict[str, Any] = {}
        self._sma_plan: Dict[str, int] = {}
        self._need_state_machine: bool = False

    def _charts_enabled(self) -> bool:
        chart_cfg = self.config.get("charts", {})
        if not isinstance(chart_cfg, dict) or not chart_cfg:
            return False
        enabled_raw = chart_cfg.get("enabled")
        if enabled_raw is None:
            return True
        return str(enabled_raw).strip().lower() not in {"false", "0", "no", ""}

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        match = LAGGED_SYMBOL_PATTERN.match(symbol)
        if match:
            return match.group("base")
        return symbol

    def _collect_symbols_from_expression(self, expression: str) -> Set[str]:
        if not expression:
            return set()
        try:
            tokens = tokenize(expression)
        except Exception:
            return set()
        symbols: Set[str] = set()
        for token in tokens:
            if token.type == "SYMBOL":
                symbols.add(self._normalize_symbol(token.value))
        return symbols

    def _collect_required_symbols(self) -> Set[str]:
        required: Set[str] = set()
        strategy_cfg = self.config.get("strategy", {})
        dsl_rules = strategy_cfg.get("dsl_rules")
        if isinstance(dsl_rules, str):
            required.update(self._collect_symbols_from_expression(dsl_rules))
        elif isinstance(dsl_rules, dict):
            for key in ("entry", "exit"):
                expr = dsl_rules.get(key)
                if isinstance(expr, str):
                    required.update(self._collect_symbols_from_expression(expr))

        strategy_name = (strategy_cfg.get("name") or "").lower()
        strategy_params = strategy_cfg.get("params", {}) if isinstance(strategy_cfg.get("params"), dict) else {}
        strategy_key_map = {
            "sma_cross": ["price_key", "volume_filter_key"],
            "ema_cross": ["price_key"],
            "rsi_threshold": ["rsi_series_key"],
            "kdj_cross": ["k_key", "d_key"],
            "cci_threshold": ["cci_key"],
            "macd_signal": ["diff_key", "dea_key"],
            "atr_breakout": ["close_key", "atr_key"],
            "boll_break": ["close_key", "upper_key", "lower_key"],
            "ma20_cci_full_toggle": ["price_key", "sma_key", "cci_key"],
        }
        for key in strategy_key_map.get(strategy_name, []):
            value = strategy_params.get(key)
            if value:
                required.add(self._normalize_symbol(str(value)))

        pos_cfg = self.config.get("position_control", {})
        mode = str(pos_cfg.get("mode", "fixed_ratio")).lower()
        if mode == "rule_based":
            rb_cfg = pos_cfg.get("rule_based", {})
            ma_key = rb_cfg.get("ma_indicator_key", "SMA")
            cci_key = rb_cfg.get("cci_indicator_key", "CCI.value")
            required.update({self._normalize_symbol(str(ma_key)), self._normalize_symbol(str(cci_key))})
        elif mode == "ma20_cci_state":
            sm_cfg = pos_cfg.get("state_machine", {})
            ma_key = sm_cfg.get("ma_indicator_key", "SMA")
            cci_key = sm_cfg.get("cci_indicator_key", "CCI.value")
            required.update({self._normalize_symbol(str(ma_key)), self._normalize_symbol(str(cci_key))})

        risk_cfg = self.config.get("risk_control", {})
        try:
            atr_mult = float(risk_cfg.get("atr_multiplier", 0.0) or 0.0)
        except (TypeError, ValueError):
            atr_mult = 0.0
        if atr_mult > 0:
            required.add("ATR.value")

        if self._charts_enabled():
            chart_cfg = self.config.get("charts", {})
            indicators_cfg = chart_cfg.get("indicators_on_chart")
            if isinstance(indicators_cfg, str):
                for item in indicators_cfg.split(","):
                    symbol = item.strip()
                    if symbol:
                        required.add(self._normalize_symbol(symbol))
            rvol_cfg = chart_cfg.get("rvol_indicator_key")
            if isinstance(rvol_cfg, str):
                for item in rvol_cfg.split(","):
                    symbol = item.strip()
                    if symbol:
                        required.add(self._normalize_symbol(symbol))
            elif isinstance(rvol_cfg, (list, tuple, set)):
                for item in rvol_cfg:
                    symbol = str(item).strip()
                    if symbol:
                        required.add(self._normalize_symbol(symbol))
            strategy_indicator_only = str(chart_cfg.get("strategy_indicator_only", "true")).lower() != "false"
            if strategy_indicator_only and strategy_name == "sma_cross":
                try:
                    fast_window = int(strategy_params.get("fast_window", 1) or 1)
                except (TypeError, ValueError):
                    fast_window = 1
                required.add("SMA")
                if fast_window > 1:
                    required.add("SMA.fast")
        return required

    def _build_indicator_plan(self) -> Dict[str, Any]:
        required = self._collect_required_symbols()
        need_state_machine = any(symbol.startswith("STATE.") for symbol in required)
        sma_keys = {symbol for symbol in required if symbol.startswith("SMA")}
        sma_plan = self._resolve_sma_plan(sma_keys, include_state_machine=need_state_machine)

        def _has_prefix(prefix: str) -> bool:
            return any(symbol.startswith(prefix) for symbol in required)

        rvol_windows: Set[int] = set()
        for symbol in required:
            match = re.match(r"^RVOL(\d+)$", symbol)
            if match:
                rvol_windows.add(int(match.group(1)))
        rvol_window = None
        if rvol_windows:
            if len(rvol_windows) > 1:
                raise ValueError(f"检测到多个 RVOL 窗口: {sorted(rvol_windows)}，当前仅支持单一窗口")
            rvol_window = next(iter(rvol_windows))

        plan = {
            "required_symbols": required,
            "need_state_machine": need_state_machine,
            "sma_plan": sma_plan,
            "need_ema": _has_prefix("EMA."),
            "need_rsi": _has_prefix("RSI."),
            "need_kdj": _has_prefix("KDJ."),
            "need_atr": _has_prefix("ATR."),
            "need_boll": _has_prefix("BOLL."),
            "need_macd": _has_prefix("MACD."),
            "need_wma": _has_prefix("WMA."),
            "need_roc": _has_prefix("ROC."),
            "need_stoch": _has_prefix("STOCH."),
            "need_adx": _has_prefix("ADX."),
            "need_cci": _has_prefix("CCI."),
            "need_obv": _has_prefix("OBV."),
            "need_mfi": _has_prefix("MFI."),
            "need_vwap": _has_prefix("VWAP."),
            "rvol_window": rvol_window,
        }
        return plan

    def compute(
        self, panel_data: Dict[str, pd.DataFrame]
    ) -> Tuple[
        Dict[str, Dict[str, pd.Series]],
        Dict[str, Dict[str, pd.Series]],
        List[str],
        Dict[str, Any],
    ]:
        """完成指标计算并返回 (原始指标, 标准化信号, 策略绘图字段, GPU 状态)"""
        self.logger.info("进入指标计算函数，面板股票数=%s", len(panel_data))
        plan = self._build_indicator_plan()
        self._indicator_plan = plan
        self._need_state_machine = bool(plan.get("need_state_machine"))
        self._sma_plan = plan.get("sma_plan", {}) or {}
        gpu_cfg = self.config.get("gpu", {})
        enabled_flag = str(gpu_cfg.get("enabled", "true")).lower() == "true"
        use_fp64 = str(gpu_cfg.get("prefer_fp64")).lower() == "true"
        indicator_mapping: Dict[str, Dict[str, pd.Series]] = {}
        gpu_engine = None
        cpu_engine = None
        gpu_context = None
        if enabled_flag and CUPY_AVAILABLE:
            self.logger.info("指标准备: GPU 模式启用，尝试初始化 GPU 引擎")
            streams = int(gpu_cfg.get("streams") or 1)
            gpu_context = GPUContextManager(stream_count=streams, logger=self.logger)
            self.gpu_state = gpu_context.snapshot_state()
            self.logger.info("GPU 状态: %s", self.gpu_state)
            if gpu_context.available:
                gpu_engine = GPUIndicatorEngine(use_fp64=use_fp64, logger=self.logger)
            else:
                cpu_engine = CPUIndicatorEngine(logger=self.logger)
        else:
            reason = "gpu.disabled" if not enabled_flag else CUPY_INIT_ERROR
            self.gpu_state = {"device": "cpu", "reason": reason}
            self.logger.info("GPU 已禁用或不可用，改用 CPU 计算: %s", self.gpu_state)
            cpu_engine = CPUIndicatorEngine(logger=self.logger)
        if cpu_engine:
            self.logger.info("CPU 指标引擎就绪")
        if gpu_engine:
            self.logger.info("GPU 指标引擎就绪")

        batch_size = int(gpu_cfg.get("batch_size_stocks") or len(panel_data))
        tickers = list(panel_data.keys())
        batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]
        batches = self._rebalance_batches(batches, batch_size)
        rvol_window = plan.get("rvol_window")
        rvol_column = f"RVOL{rvol_window}" if rvol_window is not None else None
        sma_plan = self._sma_plan
        cci_cfg = self._resolve_cci_config() if plan.get("need_cci") else None
        wma_window = self._window_param("wma", "window") if plan.get("need_wma") else None
        roc_window = self._window_param("roc", "window") if plan.get("need_roc") else None
        adx_window = self._window_param("adx", "window") if plan.get("need_adx") else None
        stoch_cfg = self._resolve_stoch_config() if plan.get("need_stoch") else None
        mfi_window = self._window_param("mfi", "window") if plan.get("need_mfi") else None
        obv_enabled = bool(plan.get("need_obv"))
        vwap_enabled = bool(plan.get("need_vwap"))
        if plan.get("need_cci") and cci_cfg is None:
            raise ValueError("指标 CCI 被使用但 indicator_params.cci.window 未配置")
        if plan.get("need_stoch") and stoch_cfg is None:
            raise ValueError("指标 STOCH 被使用但 indicator_params.stoch.window 未配置")

        for batch_idx, batch in enumerate(batches):
            self.logger.info("指标计算批次开始: 序号=%s 股票数=%s", batch_idx, len(batch))
            frames = [panel_data[ts] for ts in batch]
            close_matrix = np.stack([frame["close"].to_numpy() for frame in frames])
            high_matrix = np.stack([frame["high"].to_numpy() for frame in frames])
            low_matrix = np.stack([frame["low"].to_numpy() for frame in frames])
            volume_arrays = []
            volume_flags = []
            amount_arrays = []
            amount_flags = []
            for frame in frames:
                if "volume" in frame.columns:
                    volume_arrays.append(frame["volume"].to_numpy())
                    volume_flags.append(True)
                elif "vol" in frame.columns:
                    volume_arrays.append(frame["vol"].to_numpy())
                    volume_flags.append(True)
                else:
                    volume_arrays.append(np.zeros_like(frame["close"].to_numpy()))
                    volume_flags.append(False)
                if "amount" in frame.columns:
                    amount_arrays.append(frame["amount"].to_numpy())
                    amount_flags.append(True)
                else:
                    amount_arrays.append(np.zeros_like(frame["close"].to_numpy()))
                    amount_flags.append(False)
            volume_matrix = np.stack(volume_arrays)
            amount_matrix = np.stack(amount_arrays)
            index_list = frames[0].index
            if gpu_engine and gpu_engine.available:
                ema_gpu = None
                rsi_gpu = None
                k_gpu = d_gpu = j_gpu = None
                atr_gpu = None
                if plan.get("need_ema"):
                    ema_gpu = gpu_engine.compute_ema(close_matrix, self._alpha_from_window("ema"))
                if plan.get("need_rsi"):
                    rsi_gpu = gpu_engine.compute_rsi(close_matrix, self._window_param("rsi", "window"))
                if plan.get("need_kdj"):
                    k_gpu, d_gpu, j_gpu = gpu_engine.compute_kdj(
                        high_matrix,
                        low_matrix,
                        close_matrix,
                        self._window_param("kdj", "n"),
                        self._window_param("kdj", "k"),
                        self._window_param("kdj", "d"),
                    )
                if plan.get("need_atr"):
                    atr_gpu = gpu_engine.compute_atr(high_matrix, low_matrix, close_matrix, self._window_param("atr", "window"))
                sma_outputs: Dict[int, Any] = {}
                if sma_plan:
                    for window in sorted(set(sma_plan.values())):
                        sma_outputs[window] = gpu_engine.compute_sma(close_matrix, window)
                wma_gpu = None
                if wma_window is not None:
                    wma_gpu = gpu_engine.compute_wma(close_matrix, wma_window)
                roc_gpu = None
                if roc_window is not None:
                    roc_gpu = gpu_engine.compute_roc(close_matrix, roc_window)
                stoch_k_gpu = None
                stoch_d_gpu = None
                if stoch_cfg:
                    stoch_window, stoch_k, stoch_d = stoch_cfg
                    stoch_k_gpu, stoch_d_gpu = gpu_engine.compute_stoch(
                        high_matrix,
                        low_matrix,
                        close_matrix,
                        stoch_window,
                        stoch_k,
                        stoch_d,
                    )
                adx_gpu = None
                if adx_window is not None:
                    adx_gpu = gpu_engine.compute_adx(high_matrix, low_matrix, close_matrix, adx_window)
                cci_gpu = None
                if cci_cfg:
                    cci_window, cci_constant = cci_cfg
                    cci_gpu = gpu_engine.compute_cci(high_matrix, low_matrix, close_matrix, cci_window, cci_constant)
                obv_gpu = None
                if obv_enabled:
                    obv_gpu = gpu_engine.compute_obv(close_matrix, volume_matrix)
                mfi_gpu = None
                if mfi_window is not None:
                    mfi_gpu = gpu_engine.compute_mfi(high_matrix, low_matrix, close_matrix, volume_matrix, mfi_window)
                vwap_gpu = None
                if vwap_enabled:
                    vwap_gpu = gpu_engine.compute_vwap(volume_matrix, amount_matrix)
                mid_gpu = upper_gpu = lower_gpu = None
                if plan.get("need_boll"):
                    boll_cfg = self.config.get("indicator_params", {}).get("boll", {})
                    mid_gpu, upper_gpu, lower_gpu = gpu_engine.compute_boll(
                        close_matrix,
                        self._window_param("boll", "window", default=20),
                        float(boll_cfg.get("band_width", 2.0)),
                    )
                diff_gpu = dea_gpu = hist_gpu = None
                if plan.get("need_macd"):
                    diff_gpu, dea_gpu, hist_gpu = gpu_engine.compute_macd(
                        close_matrix,
                        self._alpha_from_window("macd_fast"),
                        self._alpha_from_window("macd_slow"),
                        self._alpha_from_window("macd_signal"),
                    )
                rvol_gpu = None
                if rvol_window is not None:
                    rvol_gpu = gpu_engine.compute_rvol(volume_matrix, rvol_window)
                to_numpy = cp.asnumpy if cp is not None else np.asarray
                for idx, ts in enumerate(batch):
                    mapping: Dict[str, pd.Series] = {
                        "VOL.value": pd.Series(volume_matrix[idx], index=index_list),
                        "PRICE.close": frames[idx]["close"],
                    }
                    if ema_gpu is not None:
                        mapping["EMA.value"] = pd.Series(to_numpy(ema_gpu[idx]), index=index_list)
                    if rsi_gpu is not None:
                        mapping["RSI.value"] = pd.Series(to_numpy(rsi_gpu[idx]), index=index_list)
                    if k_gpu is not None and d_gpu is not None and j_gpu is not None:
                        mapping["KDJ.K"] = pd.Series(to_numpy(k_gpu[idx]), index=index_list)
                        mapping["KDJ.D"] = pd.Series(to_numpy(d_gpu[idx]), index=index_list)
                        mapping["KDJ.J"] = pd.Series(to_numpy(j_gpu[idx]), index=index_list)
                    if atr_gpu is not None:
                        mapping["ATR.value"] = pd.Series(to_numpy(atr_gpu[idx]), index=index_list)
                    if mid_gpu is not None and upper_gpu is not None and lower_gpu is not None:
                        mapping["BOLL.mid"] = pd.Series(to_numpy(mid_gpu[idx]), index=index_list)
                        mapping["BOLL.upper"] = pd.Series(to_numpy(upper_gpu[idx]), index=index_list)
                        mapping["BOLL.lower"] = pd.Series(to_numpy(lower_gpu[idx]), index=index_list)
                    if diff_gpu is not None and dea_gpu is not None and hist_gpu is not None:
                        mapping["MACD.diff"] = pd.Series(to_numpy(diff_gpu[idx]), index=index_list)
                        mapping["MACD.dea"] = pd.Series(to_numpy(dea_gpu[idx]), index=index_list)
                        mapping["MACD.hist"] = pd.Series(to_numpy(hist_gpu[idx]), index=index_list)
                    indicator_mapping[ts] = mapping
                    if rvol_gpu is not None and rvol_column:
                        indicator_mapping[ts][rvol_column] = pd.Series(to_numpy(rvol_gpu[idx]), index=index_list)
                    if cci_gpu is not None:
                        indicator_mapping[ts]["CCI.value"] = pd.Series(to_numpy(cci_gpu[idx]), index=index_list)
                    if wma_gpu is not None:
                        indicator_mapping[ts]["WMA.value"] = pd.Series(to_numpy(wma_gpu[idx]), index=index_list)
                    if roc_gpu is not None:
                        indicator_mapping[ts]["ROC.value"] = pd.Series(to_numpy(roc_gpu[idx]), index=index_list)
                    if stoch_k_gpu is not None and stoch_d_gpu is not None:
                        indicator_mapping[ts]["STOCH.K"] = pd.Series(to_numpy(stoch_k_gpu[idx]), index=index_list)
                        indicator_mapping[ts]["STOCH.D"] = pd.Series(to_numpy(stoch_d_gpu[idx]), index=index_list)
                    if adx_gpu is not None:
                        indicator_mapping[ts]["ADX.value"] = pd.Series(to_numpy(adx_gpu[idx]), index=index_list)
                    if obv_gpu is not None:
                        if volume_flags[idx]:
                            indicator_mapping[ts]["OBV.value"] = pd.Series(to_numpy(obv_gpu[idx]), index=index_list)
                        else:
                            indicator_mapping[ts]["OBV.value"] = pd.Series(np.full_like(close_matrix[idx], np.nan), index=index_list)
                    if mfi_gpu is not None:
                        if volume_flags[idx]:
                            indicator_mapping[ts]["MFI.value"] = pd.Series(to_numpy(mfi_gpu[idx]), index=index_list)
                        else:
                            indicator_mapping[ts]["MFI.value"] = pd.Series(np.full_like(close_matrix[idx], np.nan), index=index_list)
                    if vwap_gpu is not None:
                        if volume_flags[idx] and amount_flags[idx]:
                            indicator_mapping[ts]["VWAP.value"] = pd.Series(to_numpy(vwap_gpu[idx]), index=index_list)
                        else:
                            indicator_mapping[ts]["VWAP.value"] = pd.Series(np.full_like(close_matrix[idx], np.nan), index=index_list)
                    for key, window in sma_plan.items():
                        sma_arr = sma_outputs.get(window)
                        if sma_arr is not None:
                            indicator_mapping[ts][key] = pd.Series(to_numpy(sma_arr[idx]), index=index_list)
            else:
                cpu_engine = cpu_engine or CPUIndicatorEngine(logger=self.logger)
                ema_cpu = None
                rsi_cpu = None
                k_cpu = d_cpu = j_cpu = None
                atr_cpu = None
                if plan.get("need_ema"):
                    ema_cpu = cpu_engine.compute_ema(close_matrix, self._alpha_from_window("ema"))
                if plan.get("need_rsi"):
                    rsi_cpu = cpu_engine.compute_rsi(close_matrix, self._window_param("rsi", "window"))
                if plan.get("need_kdj"):
                    k_cpu, d_cpu, j_cpu = cpu_engine.compute_kdj(
                        high_matrix,
                        low_matrix,
                        close_matrix,
                        self._window_param("kdj", "n"),
                        self._window_param("kdj", "k"),
                        self._window_param("kdj", "d"),
                    )
                if plan.get("need_atr"):
                    atr_cpu = cpu_engine.compute_atr(high_matrix, low_matrix, close_matrix, self._window_param("atr", "window"))
                sma_outputs = {}
                if sma_plan:
                    for window in sorted(set(sma_plan.values())):
                        sma_outputs[window] = cpu_engine.compute_sma(close_matrix, window)
                wma_cpu = None
                if wma_window is not None:
                    wma_cpu = cpu_engine.compute_wma(close_matrix, wma_window)
                roc_cpu = None
                if roc_window is not None:
                    roc_cpu = cpu_engine.compute_roc(close_matrix, roc_window)
                stoch_k_cpu = None
                stoch_d_cpu = None
                if stoch_cfg:
                    stoch_window, stoch_k, stoch_d = stoch_cfg
                    stoch_k_cpu, stoch_d_cpu = cpu_engine.compute_stoch(
                        high_matrix,
                        low_matrix,
                        close_matrix,
                        stoch_window,
                        stoch_k,
                        stoch_d,
                    )
                adx_cpu = None
                if adx_window is not None:
                    adx_cpu = cpu_engine.compute_adx(high_matrix, low_matrix, close_matrix, adx_window)
                cci_cpu = None
                if cci_cfg:
                    cci_window, cci_constant = cci_cfg
                    cci_cpu = cpu_engine.compute_cci(high_matrix, low_matrix, close_matrix, cci_window, cci_constant)
                obv_cpu = None
                if obv_enabled:
                    obv_cpu = cpu_engine.compute_obv(close_matrix, volume_matrix)
                mfi_cpu = None
                if mfi_window is not None:
                    mfi_cpu = cpu_engine.compute_mfi(high_matrix, low_matrix, close_matrix, volume_matrix, mfi_window)
                vwap_cpu = None
                if vwap_enabled:
                    vwap_cpu = cpu_engine.compute_vwap(volume_matrix, amount_matrix)
                mid_cpu = upper_cpu = lower_cpu = None
                if plan.get("need_boll"):
                    boll_cfg = self.config.get("indicator_params", {}).get("boll", {})
                    mid_cpu, upper_cpu, lower_cpu = cpu_engine.compute_boll(
                        close_matrix,
                        self._window_param("boll", "window", default=20),
                        float(boll_cfg.get("band_width", 2.0)),
                    )
                diff_cpu = dea_cpu = hist_cpu = None
                if plan.get("need_macd"):
                    diff_cpu, dea_cpu, hist_cpu = cpu_engine.compute_macd(
                        close_matrix,
                        self._alpha_from_window("macd_fast"),
                        self._alpha_from_window("macd_slow"),
                        self._alpha_from_window("macd_signal"),
                    )
                rvol_cpu = None
                if rvol_window is not None:
                    rvol_cpu = cpu_engine.compute_rvol(volume_matrix, rvol_window)
                for idx, ts in enumerate(batch):
                    mapping: Dict[str, pd.Series] = {
                        "VOL.value": pd.Series(volume_matrix[idx], index=index_list),
                        "PRICE.close": frames[idx]["close"],
                    }
                    if ema_cpu is not None:
                        mapping["EMA.value"] = pd.Series(ema_cpu[idx], index=index_list)
                    if rsi_cpu is not None:
                        mapping["RSI.value"] = pd.Series(rsi_cpu[idx], index=index_list)
                    if k_cpu is not None and d_cpu is not None and j_cpu is not None:
                        mapping["KDJ.K"] = pd.Series(k_cpu[idx], index=index_list)
                        mapping["KDJ.D"] = pd.Series(d_cpu[idx], index=index_list)
                        mapping["KDJ.J"] = pd.Series(j_cpu[idx], index=index_list)
                    if atr_cpu is not None:
                        mapping["ATR.value"] = pd.Series(atr_cpu[idx], index=index_list)
                    if mid_cpu is not None and upper_cpu is not None and lower_cpu is not None:
                        mapping["BOLL.mid"] = pd.Series(mid_cpu[idx], index=index_list)
                        mapping["BOLL.upper"] = pd.Series(upper_cpu[idx], index=index_list)
                        mapping["BOLL.lower"] = pd.Series(lower_cpu[idx], index=index_list)
                    if diff_cpu is not None and dea_cpu is not None and hist_cpu is not None:
                        mapping["MACD.diff"] = pd.Series(diff_cpu[idx], index=index_list)
                        mapping["MACD.dea"] = pd.Series(dea_cpu[idx], index=index_list)
                        mapping["MACD.hist"] = pd.Series(hist_cpu[idx], index=index_list)
                    indicator_mapping[ts] = mapping
                    if rvol_cpu is not None and rvol_column:
                        indicator_mapping[ts][rvol_column] = pd.Series(rvol_cpu[idx], index=index_list)
                    if cci_cpu is not None:
                        indicator_mapping[ts]["CCI.value"] = pd.Series(cci_cpu[idx], index=index_list)
                    if wma_cpu is not None:
                        indicator_mapping[ts]["WMA.value"] = pd.Series(wma_cpu[idx], index=index_list)
                    if roc_cpu is not None:
                        indicator_mapping[ts]["ROC.value"] = pd.Series(roc_cpu[idx], index=index_list)
                    if stoch_k_cpu is not None and stoch_d_cpu is not None:
                        indicator_mapping[ts]["STOCH.K"] = pd.Series(stoch_k_cpu[idx], index=index_list)
                        indicator_mapping[ts]["STOCH.D"] = pd.Series(stoch_d_cpu[idx], index=index_list)
                    if adx_cpu is not None:
                        indicator_mapping[ts]["ADX.value"] = pd.Series(adx_cpu[idx], index=index_list)
                    if obv_cpu is not None:
                        if volume_flags[idx]:
                            indicator_mapping[ts]["OBV.value"] = pd.Series(obv_cpu[idx], index=index_list)
                        else:
                            indicator_mapping[ts]["OBV.value"] = pd.Series(np.full_like(close_matrix[idx], np.nan), index=index_list)
                    if mfi_cpu is not None:
                        if volume_flags[idx]:
                            indicator_mapping[ts]["MFI.value"] = pd.Series(mfi_cpu[idx], index=index_list)
                        else:
                            indicator_mapping[ts]["MFI.value"] = pd.Series(np.full_like(close_matrix[idx], np.nan), index=index_list)
                    if vwap_cpu is not None:
                        if volume_flags[idx] and amount_flags[idx]:
                            indicator_mapping[ts]["VWAP.value"] = pd.Series(vwap_cpu[idx], index=index_list)
                        else:
                            indicator_mapping[ts]["VWAP.value"] = pd.Series(np.full_like(close_matrix[idx], np.nan), index=index_list)
                    for key, window in sma_plan.items():
                        sma_arr = sma_outputs.get(window)
                        if sma_arr is not None:
                            indicator_mapping[ts][key] = pd.Series(sma_arr[idx], index=index_list)
        self._append_additional_indicators(indicator_mapping, panel_data)
        self._attach_strategy_indicators(indicator_mapping, panel_data)
        standardized = {ts: standardize_signals(indicator_mapping[ts]) for ts in indicator_mapping}
        return indicator_mapping, standardized, self.strategy_plot_indicators, self.gpu_state

    # --- 辅助方法 --------------------------------------------------------
    @staticmethod
    def _rebalance_batches(batches: List[List[str]], batch_size: int) -> List[List[str]]:
        if len(batches) < 2:
            return batches
        tail = batches[-1]
        threshold = max(1, batch_size // 2)
        if len(tail) >= threshold:
            return batches
        merged = batches[-2] + tail
        split_point = (len(merged) + 1) // 2
        batches[-2] = merged[:split_point]
        new_tail = merged[split_point:]
        if new_tail:
            batches[-1] = new_tail
        else:
            batches.pop()
        return batches

    def _append_additional_indicators(
        self,
        indicator_mapping: Dict[str, Dict[str, pd.Series]],
        panel_data: Dict[str, pd.DataFrame],
    ) -> None:
        if self._need_state_machine:
            self._append_state_machine_indicators(indicator_mapping, panel_data)

    def _append_state_machine_indicators(
        self,
        indicator_mapping: Dict[str, Dict[str, pd.Series]],
        panel_data: Dict[str, pd.DataFrame],
    ) -> None:
        params = self.config.get("indicator_params", {})
        cfg = params.get("state_machine") or {}
        enabled = str(cfg.get("enabled", "false")).strip().lower()
        if not self._need_state_machine and enabled in {"false", "0", "no", ""}:
            return
        sma_windows = cfg.get("sma_windows") or [20, 50, 200]
        slope_window = int(cfg.get("slope_window", 20))
        trend_gap_threshold = float(cfg.get("trend_gap_threshold", 0.03))
        slope_threshold = float(cfg.get("slope_threshold", 0.015))
        required_windows = set(int(win) for win in sma_windows)
        for required in (20, 50, 200):
            required_windows.add(required)
        for ts_code, frame in panel_data.items():
            if "close" not in frame:
                continue
            close = frame["close"].astype(float)
            mapping = indicator_mapping.setdefault(ts_code, {})
            sma_series: Dict[int, pd.Series] = {}
            for window in sorted(required_windows):
                series = mapping.get(f"SMA.w{window}")
                if series is None:
                    sma_series = {}
                    break
                sma_series[window] = series
            sma20 = sma_series.get(20)
            sma50 = sma_series.get(50)
            sma200 = sma_series.get(200)
            if sma20 is None or sma50 is None or sma200 is None:
                continue
            trend_gap = (sma50 - sma200).abs() / close.replace(0, np.nan)
            slope200 = (sma200 - sma200.shift(slope_window)).abs() / sma200.replace(0, np.nan)
            trend_regime = (trend_gap >= trend_gap_threshold) | (slope200 >= slope_threshold)
            trend_regime = trend_regime.fillna(False)
            range_regime = ~trend_regime
            trend_filter = ((close > sma200) & (sma50 >= sma200)).fillna(False)
            below_mask = (close < sma20) & sma20.notna()
            below_count = self._consecutive_count_series(below_mask)
            mapping["STATE.TrendGap"] = trend_gap
            mapping["STATE.Slope200"] = slope200
            mapping["STATE.TrendRegime"] = trend_regime
            mapping["STATE.RangeRegime"] = range_regime
            mapping["STATE.TrendFilter"] = trend_filter
            mapping["STATE.below_sma20_count"] = below_count

    @staticmethod
    def _consecutive_count_series(mask: pd.Series) -> pd.Series:
        values = mask.fillna(False).to_numpy(dtype=bool, copy=True)
        counts = np.zeros_like(values, dtype=float)
        running = 0
        for idx, flag in enumerate(values):
            running = running + 1 if flag else 0
            counts[idx] = running
        return pd.Series(counts, index=mask.index)

    def _attach_strategy_indicators(
        self,
        indicator_mapping: Dict[str, Dict[str, pd.Series]],
        panel_data: Dict[str, pd.DataFrame],
    ) -> None:
        strategy_cfg = self.config.get("strategy", {})
        name = (strategy_cfg.get("name") or "").lower()
        params = strategy_cfg.get("params", {})
        fast_window = max(int(params.get("fast_window", 1)), 1)
        sma_plan = self._sma_plan or {}
        if name == "sma_cross" and fast_window > 1:
            self.strategy_plot_indicators = ["SMA.fast", "SMA"]
        elif "SMA" in sma_plan:
            self.strategy_plot_indicators = ["SMA"]
        else:
            self.strategy_plot_indicators = []

    def _resolve_sma_plan(
        self,
        requested_keys: Optional[Set[str]] = None,
        *,
        include_state_machine: bool = False,
    ) -> Dict[str, int]:
        if requested_keys is None:
            requested_keys = set()
        requested_keys = {str(key) for key in requested_keys if key}
        if not requested_keys and not include_state_machine:
            return {}
        params = self.config.get("indicator_params", {})
        sma_cfg = params.get("sma") if isinstance(params.get("sma"), dict) else {}
        state_cfg = params.get("state_machine") if isinstance(params.get("state_machine"), dict) else {}
        cfg_window = sma_cfg.get("window") if isinstance(sma_cfg, dict) else None
        strategy_cfg = self.config.get("strategy", {})
        strategy_params = strategy_cfg.get("params", {}) if isinstance(strategy_cfg.get("params"), dict) else {}
        name = (strategy_cfg.get("name") or "").lower()
        slow_window_raw = strategy_params.get("slow_window")
        fast_window_raw = strategy_params.get("fast_window")
        sma_key = strategy_params.get("sma_key")
        plan: Dict[str, int] = {}
        if "SMA" in requested_keys:
            if slow_window_raw is not None:
                primary = int(slow_window_raw)
            elif cfg_window is not None:
                primary = int(cfg_window)
            elif sma_key or name in {"sma_cross", "ma20_cci_full_toggle"}:
                primary = 20
            else:
                primary = 20
            plan["SMA"] = max(primary, 1)
        if "SMA.fast" in requested_keys:
            if fast_window_raw is None:
                raise ValueError("使用 SMA.fast 但 strategy.params.fast_window 未配置")
            fast_window = int(fast_window_raw)
            if fast_window <= 1:
                raise ValueError("SMA.fast 需要 fast_window > 1")
            plan["SMA.fast"] = max(fast_window, 1)
        for key in requested_keys:
            if key.startswith("SMA.w"):
                window_text = key.replace("SMA.w", "", 1)
                if window_text.isdigit():
                    window = int(window_text)
                    plan[key] = max(window, 1)
        if include_state_machine:
            sma_windows = state_cfg.get("sma_windows") if isinstance(state_cfg, dict) else None
            window_list = sma_windows or [20, 50, 200]
            required = {int(win) for win in window_list if win is not None}
            required.update({20, 50, 200})
            for window in sorted(required):
                key = f"SMA.w{window}"
                if key not in plan:
                    plan[key] = max(window, 1)
        return plan

    def _resolve_cci_config(self) -> Optional[Tuple[int, float]]:
        params = self.config.get("indicator_params", {})
        cci_cfg = params.get("cci")
        if not isinstance(cci_cfg, dict):
            return None
        window = cci_cfg.get("window")
        if window is None:
            return None
        window = max(int(window), 1)
        constant = float(cci_cfg.get("constant", 0.015) or 0.015)
        if constant == 0:
            constant = 0.015
        return window, constant

    def _resolve_stoch_config(self) -> Optional[Tuple[int, int, int]]:
        params = self.config.get("indicator_params", {})
        stoch_cfg = params.get("stoch")
        if not isinstance(stoch_cfg, dict):
            return None
        window = stoch_cfg.get("window")
        if window is None:
            return None
        window = max(int(window), 1)
        k_smooth = max(int(stoch_cfg.get("k", 3) or 3), 1)
        d_smooth = max(int(stoch_cfg.get("d", 3) or 3), 1)
        return window, k_smooth, d_smooth

    def _resolve_bool_indicator(self, indicator: str) -> bool:
        params = self.config.get("indicator_params", {})
        cfg = params.get(indicator)
        if cfg is None:
            return False
        if isinstance(cfg, dict):
            enabled = cfg.get("enabled")
            if enabled is None:
                return True
            return str(enabled).strip().lower() not in {"false", "0", "no", ""}
        return True

    def _alpha_from_window(self, key: str, default: Optional[int] = None) -> float:
        params = self.config.get("indicator_params", {})
        window_cfg = params.get(key, {})
        window = int(window_cfg.get("window") or default or 12)
        return 2.0 / (window + 1.0)

    def _window_param(self, indicator: str, field: str, default: Optional[int] = None) -> int:
        params = self.config.get("indicator_params", {})
        indicator_cfg = params.get(indicator, {})
        value = indicator_cfg.get(field, default)
        if value is None:
            raise ValueError(f"indicator_params.{indicator}.{field} 未配置且无默认值")
        return int(value)

    def _optional_window_param(self, indicator: str, field: str, default: Optional[int] = None) -> Optional[int]:
        params = self.config.get("indicator_params", {})
        indicator_cfg = params.get(indicator, {})
        value = indicator_cfg.get(field, default)
        if value is None:
            return None
        return int(value)
