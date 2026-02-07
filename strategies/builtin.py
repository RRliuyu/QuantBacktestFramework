# 整体运行逻辑: 提供内置指标型策略的信号定义，全部参数化并通过 StrategyRegistry 注册
from __future__ import annotations  # 本行作用: 启用前向引用支持类型提示

import logging  # 本行作用: 引入 logging 用于输出策略计算日志
from typing import Any, Dict  # 本行作用: 引入类型提示声明字典类型

import numpy as np  # 本行作用: 引入 numpy 进行数值运算
import pandas as pd  # 本行作用: 引入 pandas 处理时间序列

from .base import strategy_registry, validate_strategy_output  # 本行作用: 引入策略注册器与输出校验工具


def _require_series(market_data: Dict[str, pd.Series], key: str) -> pd.Series:
    """函数作用+运行流程: 从行情字典中获取必需序列并在缺失时抛错"""
    if key not in market_data:  # 本行作用: 检查行情字典中是否包含目标键
        raise KeyError(f"行情缺失字段: {key}")  # 本行作用: 抛出异常提示调用者补全数据
    series = market_data[key]  # 本行作用: 读取目标序列
    if not isinstance(series, (pd.Series, pd.DataFrame)):  # 本行作用: 校验类型
        raise TypeError(f"{key} 必须为 pandas Series/DataFrame")  # 本行作用: 抛出类型错误提示
    return series.squeeze()  # 本行作用: 将 DataFrame 扁平为 Series 以便后续运算


def _ensure_params(params: Dict[str, Any], required_keys) -> None:
    """函数作用+运行流程: 校验策略参数字典是否包含指定键"""
    missing = [key for key in required_keys if key not in params]  # 本行作用: 构建缺失列表
    if missing:  # 本行作用: 判断是否有缺失
        raise ValueError(f"策略参数缺失: {missing}")  # 本行作用: 抛出异常提醒


def _to_bool(value: Any) -> bool:
    """函数作用+运行流程: 将多种表示形式的布尔值转换为 bool"""
    if isinstance(value, bool):  # 本行作用: 若已为布尔类型则直接返回
        return value  # 本行作用: 返回原值
    if isinstance(value, str):  # 本行作用: 若为字符串则进行标准化
        lowered = value.strip().lower()  # 本行作用: 去除空白并小写化
        if lowered in {"true", "1", "yes", "y"}:  # 本行作用: 判断为真值集合
            return True  # 本行作用: 返回 True
        if lowered in {"false", "0", "no", "n"}:  # 本行作用: 判断为假值集合
            return False  # 本行作用: 返回 False
    if isinstance(value, (int, float)):  # 本行作用: 若为数值则非零视为 True
        return bool(value)  # 本行作用: 转换为布尔
    raise ValueError(f"无法解析布尔参数: {value}")  # 本行作用: 对无法解析的值抛出异常


def _init_logger() -> logging.Logger:
    """函数作用+运行流程: 为策略模块创建日志记录器"""
    logger = logging.getLogger("strategies.builtin")  # 本行作用: 获取命名记录器
    logger.setLevel(logging.INFO)  # 本行作用: 设置日志等级
    return logger  # 本行作用: 返回记录器


LOGGER = _init_logger()  # 本行作用: 初始化模块级日志记录器


def sma_cross_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 根据快慢 SMA 金叉/死叉生成买卖信号"""
    _ensure_params(params, ["fast_window", "slow_window", "price_key", "confirmation"])  # 本行作用: 校验必要参数
    price_series = _require_series(market_data, params["price_key"])  # 本行作用: 获取价格序列
    fast_window = int(params["fast_window"])  # 本行作用: 将快线窗口转换为整数
    slow_window = int(params["slow_window"])  # 本行作用: 将慢线窗口转换为整数
    fast_ma = price_series.rolling(window=fast_window, min_periods=fast_window).mean()  # 本行作用: 计算快线 SMA 并处理窗口不足
    slow_ma = price_series.rolling(window=slow_window, min_periods=slow_window).mean()  # 本行作用: 计算慢线 SMA
    diff = fast_ma - slow_ma  # 本行作用: 计算快慢差作为评分参考
    cross_up = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))  # 本行作用: 判断金叉发生点
    cross_down = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))  # 本行作用: 判断死叉发生点
    confirmation = int(params["confirmation"])  # 本行作用: 获取信号确认滞后步数
    buy_signal = cross_up.copy()  # 本行作用: 初始化买入信号
    sell_signal = cross_down.copy()  # 本行作用: 初始化卖出信号
    volume_filter_key = params.get("volume_filter_key")
    volume_min = params.get("volume_min")
    volume_filter = None
    if volume_filter_key and volume_min is not None:  # 本行作用: 当配置成交量过滤条件时启用
        rvol_series = _require_series(market_data, volume_filter_key)  # 本行作用: 获取 RVOL 序列
        threshold = float(volume_min)  # 本行作用: 解析阈值
        volume_filter = (rvol_series >= threshold).reindex(buy_signal.index).fillna(False)  # 本行作用: 构造布尔过滤
        buy_signal = buy_signal & volume_filter  # 本行作用: 将成交量过滤应用到买入信号
    if confirmation > 0:  # 本行作用: 当需要信号去抖时执行滞后
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 将信号向后平移并填充
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 将信号向后平移并填充
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": diff}  # 本行作用: 构建输出字典
    validate_strategy_output(output)  # 本行作用: 校验输出结构
    volume_note = ""
    if volume_filter is not None:
        volume_note = f" volume_filter={volume_filter_key}>={float(volume_min)}"
    LOGGER.info("策略 SMA 金叉计算完成，窗口 fast=%s slow=%s%s", fast_window, slow_window, volume_note)  # 本行作用: 记录日志
    return output  # 本行作用: 返回策略结果


def ema_cross_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 使用指数均线金叉/死叉生成信号"""
    _ensure_params(params, ["fast_span", "slow_span", "price_key", "adjust", "confirmation"])  # 本行作用: 校验必要参数
    price_series = _require_series(market_data, params["price_key"])  # 本行作用: 获取价格序列
    fast_span = int(params["fast_span"])  # 本行作用: 转换快速 EMA span
    slow_span = int(params["slow_span"])  # 本行作用: 转换慢速 EMA span
    adjust_flag = _to_bool(params["adjust"])  # 本行作用: 解析是否使用无偏估计
    fast_ema = price_series.ewm(span=fast_span, adjust=adjust_flag).mean()  # 本行作用: 计算快线 EMA
    slow_ema = price_series.ewm(span=slow_span, adjust=adjust_flag).mean()  # 本行作用: 计算慢线 EMA
    diff = fast_ema - slow_ema  # 本行作用: 计算差值作为评分
    cross_up = (fast_ema > slow_ema) & (fast_ema.shift(1) <= slow_ema.shift(1))  # 本行作用: 金叉检测
    cross_down = (fast_ema < slow_ema) & (fast_ema.shift(1) >= slow_ema.shift(1))  # 本行作用: 死叉检测
    confirmation = int(params["confirmation"])  # 本行作用: 获取确认步数
    buy_signal = cross_up.copy()  # 本行作用: 初始化买信号
    sell_signal = cross_down.copy()  # 本行作用: 初始化卖信号
    if confirmation > 0:  # 本行作用: 判断是否需要滞后确认
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 平移买信号
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 平移卖信号
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": diff}  # 本行作用: 构建输出
    validate_strategy_output(output)  # 本行作用: 校验输出
    LOGGER.info("策略 EMA 金叉计算完成，span fast=%s slow=%s", fast_span, slow_span)  # 本行作用: 记录日志
    return output  # 本行作用: 返回结果


def rsi_threshold_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 根据 RSI 超买/超卖阈值生成信号"""
    _ensure_params(params, ["rsi_series_key", "upper", "lower", "confirmation", "compare"])  # 本行作用: 校验参数
    rsi_series = _require_series(market_data, params["rsi_series_key"])  # 本行作用: 获取 RSI 序列
    upper = float(params["upper"])  # 本行作用: 读取超买阈值
    lower = float(params["lower"])  # 本行作用: 读取超卖阈值
    compare_mode = params["compare"]  # 本行作用: 读取比较符定义（strict/weak）
    if compare_mode == "strict":  # 本行作用: 严格比较模式
        buy_condition = rsi_series < lower  # 本行作用: RSI 低于下阈触发买入
        sell_condition = rsi_series > upper  # 本行作用: RSI 高于上阈触发卖出
    else:  # 本行作用: 宽松比较模式（含等于）
        buy_condition = rsi_series <= lower  # 本行作用: 小于等于触发买入
        sell_condition = rsi_series >= upper  # 本行作用: 大于等于触发卖出
    confirmation = int(params["confirmation"])  # 本行作用: 获取滞后步数
    buy_signal = buy_condition.copy()  # 本行作用: 初始化买信号
    sell_signal = sell_condition.copy()  # 本行作用: 初始化卖信号
    if confirmation > 0:  # 本行作用: 应用滞后确认
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 平移买信号
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 平移卖信号
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": (upper - rsi_series)}  # 本行作用: 构建输出，score 表示距离超买线
    validate_strategy_output(output)  # 本行作用: 校验输出结构
    LOGGER.info("策略 RSI 阈值计算完成，upper=%s lower=%s", upper, lower)  # 本行作用: 记录日志
    return output  # 本行作用: 返回结果


def kdj_cross_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 根据 K/D 交叉与极值判断信号"""
    _ensure_params(params, ["k_key", "d_key", "upper", "lower", "confirmation"])  # 本行作用: 校验必要参数
    k_series = _require_series(market_data, params["k_key"])  # 本行作用: 获取 K 值序列
    d_series = _require_series(market_data, params["d_key"])  # 本行作用: 获取 D 值序列
    upper = float(params["upper"])  # 本行作用: 读取超买阈值
    lower = float(params["lower"])  # 本行作用: 读取超卖阈值
    cross_up = (k_series > d_series) & (k_series.shift(1) <= d_series.shift(1))  # 本行作用: 检测 K 上穿 D
    cross_down = (k_series < d_series) & (k_series.shift(1) >= d_series.shift(1))  # 本行作用: 检测 K 下穿 D
    buy_condition = cross_up & (k_series < upper)  # 本行作用: 金叉且未进入超买区域
    sell_condition = cross_down & (k_series > lower)  # 本行作用: 死叉且未进入超卖区域
    confirmation = int(params["confirmation"])  # 本行作用: 读取确认滞后
    buy_signal = buy_condition.copy()  # 本行作用: 初始化买信号
    sell_signal = sell_condition.copy()  # 本行作用: 初始化卖信号
    if confirmation > 0:  # 本行作用: 应用滞后
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后买信号
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后卖信号
    score = k_series - d_series  # 本行作用: 使用 K-D 差作为评分
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": score}  # 本行作用: 构建输出
    validate_strategy_output(output)  # 本行作用: 校验结构
    LOGGER.info("策略 KDJ 交叉完成，upper=%s lower=%s", upper, lower)  # 本行作用: 记录日志
    return output  # 本行作用: 返回结果


def cci_threshold_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 使用 CCI 指标的阈值突破生成信号"""
    _ensure_params(params, ["cci_key", "upper", "lower", "confirmation"])  # 本行作用: 校验参数
    cci_series = _require_series(market_data, params["cci_key"])  # 本行作用: 获取 CCI 序列
    upper = float(params["upper"])  # 本行作用: 读取上阈
    lower = float(params["lower"])  # 本行作用: 读取下阈
    buy_condition = (cci_series.shift(1) <= lower) & (cci_series > lower)  # 本行作用: 从下方突破下阈
    sell_condition = (cci_series.shift(1) >= upper) & (cci_series < upper)  # 本行作用: 从上方跌破上阈
    confirmation = int(params["confirmation"])  # 本行作用: 读取滞后
    buy_signal = buy_condition.copy()  # 本行作用: 初始化买信号
    sell_signal = sell_condition.copy()  # 本行作用: 初始化卖信号
    if confirmation > 0:  # 本行作用: 判断是否需要确认
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后买信号
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后卖信号
    score = -np.abs(cci_series)  # 本行作用: 评分使用距离中心的负绝对值，越小越优
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": score}  # 本行作用: 构建输出
    validate_strategy_output(output)  # 本行作用: 校验结构
    LOGGER.info("策略 CCI 阈值完成，upper=%s lower=%s", upper, lower)  # 本行作用: 记录日志
    return output  # 本行作用: 返回结果


def macd_signal_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 根据 MACD DIF 与 DEA 的交叉生成信号"""
    _ensure_params(params, ["diff_key", "dea_key", "confirmation"])  # 本行作用: 校验参数
    diff_series = _require_series(market_data, params["diff_key"])  # 本行作用: 获取 DIF 序列
    dea_series = _require_series(market_data, params["dea_key"])  # 本行作用: 获取 DEA 序列
    cross_up = (diff_series > dea_series) & (diff_series.shift(1) <= dea_series.shift(1))  # 本行作用: DIF 上穿 DEA
    cross_down = (diff_series < dea_series) & (diff_series.shift(1) >= dea_series.shift(1))  # 本行作用: DIF 下穿 DEA
    confirmation = int(params["confirmation"])  # 本行作用: 读取滞后
    buy_signal = cross_up.copy()  # 本行作用: 初始化买信号
    sell_signal = cross_down.copy()  # 本行作用: 初始化卖信号
    if confirmation > 0:  # 本行作用: 应用滞后确认
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后买信号
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后卖信号
    hist_series = diff_series - dea_series  # 本行作用: 计算 MACD 柱状图作为评分
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": hist_series}  # 本行作用: 构建输出
    validate_strategy_output(output)  # 本行作用: 校验结构
    LOGGER.info("策略 MACD 交叉完成")  # 本行作用: 记录日志
    return output  # 本行作用: 返回结果


def atr_breakout_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 使用 ATR 波动带判断价格突破"""
    _ensure_params(params, ["close_key", "atr_key", "multiplier", "confirmation"])  # 本行作用: 校验参数
    close_series = _require_series(market_data, params["close_key"])  # 本行作用: 获取收盘价序列
    atr_series = _require_series(market_data, params["atr_key"])  # 本行作用: 获取 ATR 序列
    multiplier = float(params["multiplier"])  # 本行作用: 读取带宽倍数
    upper_band = close_series.shift(1) + atr_series.shift(1) * multiplier  # 本行作用: 构造上轨（使用前一日数据防止前视）
    lower_band = close_series.shift(1) - atr_series.shift(1) * multiplier  # 本行作用: 构造下轨
    buy_condition = close_series > upper_band  # 本行作用: 收盘价突破上轨
    sell_condition = close_series < lower_band  # 本行作用: 收盘价跌破下轨
    confirmation = int(params["confirmation"])  # 本行作用: 读取滞后
    buy_signal = buy_condition.copy()  # 本行作用: 初始化买信号
    sell_signal = sell_condition.copy()  # 本行作用: 初始化卖信号
    if confirmation > 0:  # 本行作用: 应用去抖滞后
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后买信号
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后卖信号
    score = close_series - upper_band  # 本行作用: 使用价格与上轨差作为评分
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": score}  # 本行作用: 构建输出
    validate_strategy_output(output)  # 本行作用: 校验结构
    LOGGER.info("策略 ATR 突破完成，倍数=%s", multiplier)  # 本行作用: 记录日志
    return output  # 本行作用: 返回结果


def boll_break_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """函数作用+运行流程: 根据布林带突破判断买卖点"""
    _ensure_params(params, ["close_key", "upper_key", "lower_key", "confirmation"])  # 本行作用: 检查参数
    close_series = _require_series(market_data, params["close_key"])  # 本行作用: 获取收盘价
    upper_series = _require_series(market_data, params["upper_key"])  # 本行作用: 获取上轨
    lower_series = _require_series(market_data, params["lower_key"])  # 本行作用: 获取下轨
    buy_condition = close_series > upper_series  # 本行作用: 向上突破上轨触发买入
    sell_condition = close_series < lower_series  # 本行作用: 跌破下轨触发卖出
    confirmation = int(params["confirmation"])  # 本行作用: 读取滞后确认步数
    buy_signal = buy_condition.copy()  # 本行作用: 初始化买信号
    sell_signal = sell_condition.copy()  # 本行作用: 初始化卖信号
    if confirmation > 0:  # 本行作用: 判断是否应用滞后
        buy_signal = buy_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后买信号
        sell_signal = sell_signal.shift(confirmation).fillna(False)  # 本行作用: 滞后卖信号
    score = close_series - upper_series  # 本行作用: 使用价格偏离上轨作为评分
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": score}  # 本行作用: 构建输出
    validate_strategy_output(output)  # 本行作用: 校验结构
    LOGGER.info("策略 BOLL 突破完成")  # 本行作用: 记录日志
    return output  # 本行作用: 返回结果


def ma20_cci_full_toggle_strategy(market_data: Dict[str, pd.Series], params: Dict[str, Any]) -> Dict[str, Any]:
    """当价格站上 MA20 且 CCI 高于阈值时全仓买入，跌破 MA20 且 CCI 低于阈值时全仓卖出"""
    price_key = params.get("price_key", "PRICE.close")
    sma_key = params.get("sma_key", "SMA")
    cci_key = params.get("cci_key", "CCI.value")
    cci_upper = float(params.get("cci_upper", 100))
    cci_lower = float(params.get("cci_lower", -100))
    price_series = _require_series(market_data, price_key)
    sma_series = _require_series(market_data, sma_key)
    cci_series = _require_series(market_data, cci_key)
    buy_condition = (price_series > sma_series) & (cci_series > cci_upper)
    sell_condition = (price_series < sma_series) & (cci_series < cci_lower)
    buy_signal = buy_condition.fillna(False)
    sell_signal = sell_condition.fillna(False)
    score = cci_series - cci_upper
    output: Dict[str, Any] = {"buy_signal": buy_signal, "sell_signal": sell_signal, "score": score}
    validate_strategy_output(output)
    LOGGER.info("策略 ma20_cci_full_toggle 完成: cci_upper=%s cci_lower=%s", cci_upper, cci_lower)
    return output


strategy_registry.register("sma_cross", sma_cross_strategy, "SMA 金叉策略")  # 本行作用: 将 SMA 策略注册入库
strategy_registry.register("ema_cross", ema_cross_strategy, "EMA 金叉策略")  # 本行作用: 注册 EMA 策略
strategy_registry.register("rsi_threshold", rsi_threshold_strategy, "RSI 阈值策略")  # 本行作用: 注册 RSI 策略
strategy_registry.register("kdj_cross", kdj_cross_strategy, "KDJ 交叉策略")  # 本行作用: 注册 KDJ 策略
strategy_registry.register("cci_threshold", cci_threshold_strategy, "CCI 阈值策略")  # 本行作用: 注册 CCI 策略
strategy_registry.register("macd_signal", macd_signal_strategy, "MACD 信号策略")  # 本行作用: 注册 MACD 策略
strategy_registry.register("atr_breakout", atr_breakout_strategy, "ATR 突破策略")  # 本行作用: 注册 ATR 策略
strategy_registry.register("boll_break", boll_break_strategy, "布林带突破策略")  # 本行作用: 注册 BOLL 策略
strategy_registry.register("ma20_cci_full_toggle", ma20_cci_full_toggle_strategy, "MA20+CCI84 全仓切换策略")
