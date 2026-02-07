# 整体运行逻辑: 根据策略触发序列与风险参数生成目标仓位曲线，并记录每次变动的详细原因
import logging  # 本行作用: 引入 logging 记录仓位调整日志
from dataclasses import dataclass  # 本行作用: 引入 dataclass 管理配置结构
from typing import Dict, List, Optional  # 本行作用: 引入类型提示定义映射关系

import numpy as np  # 本行作用: 引入 numpy 进行向量化运算
import pandas as pd  # 本行作用: 引入 pandas 处理时间序列

LOGGER = logging.getLogger("engine.position")  # 本行作用: 初始化模块级日志记录器


@dataclass
class PyramidConfig:
    """函数作用+运行流程: 配置金字塔加减仓规则"""

    mode: str  # 本行作用: 指定加仓或减仓模式（add/reduce）
    step: float  # 本行作用: 每次加仓/减仓的增量比例
    max_step: int  # 本行作用: 最大金字塔级数
    cooldown: int  # 本行作用: 加减仓后的冷却期


@dataclass
class RiskControlConfig:
    """函数作用+运行流程: 定义风险控制参数"""

    atr_multiplier: float  # 本行作用: ATR 风险预算倍数
    max_drawdown: float  # 本行作用: 最大回撤触发比例
    take_profit: float  # 本行作用: 止盈比例
    time_stop: int  # 本行作用: 时间止损周期
    time_take: int  # 本行作用: 时间止盈周期


@dataclass
class PositionConfig:
    """函数作用+运行流程: 汇总仓位控制配置"""

    base_mode: str  # 本行作用: 定比/定额等基本模式
    base_value: float  # 本行作用: 基础仓位或资金比例
    pyramid: Optional[PyramidConfig]  # 本行作用: 金字塔配置，可为空
    risk: Optional[RiskControlConfig]  # 本行作用: 风控配置


def generate_position_curve(
    triggers: Dict[str, pd.Series],
    price_series: pd.Series,
    atr_series: pd.Series,
    config: PositionConfig,
) -> pd.Series:
    """函数作用+运行流程: 根据触发信号与配置生成目标仓位序列"""
    index = price_series.index  # 本行作用: 获取时间索引
    n_points = len(index)
    position = np.zeros(n_points, dtype=float)  # 本行作用: 用于记录目标仓位
    pyramid_level = 0  # 本行作用: 当前金字塔级数
    cooldown_counter = 0  # 本行作用: 金字塔冷却计数器
    entry_price = None  # 本行作用: 记录最近建仓价格
    peak_equity = None  # 本行作用: 记录历史最高权益用于回撤判断
    entry_time = None  # 本行作用: 记录建仓时间

    base_target = np.clip(config.base_value, 0.0, 1.0) if config.base_mode == "fixed_ratio" else config.base_value  # 本行作用: 计算基础目标

    def _align_bool(series: Optional[pd.Series]) -> np.ndarray:
        if series is None:
            return np.zeros(n_points, dtype=bool)
        return series.reindex(index).fillna(False).to_numpy(dtype=bool, copy=False)

    def _align_float(series: Optional[pd.Series], fallback_value: float = np.nan) -> np.ndarray:
        if series is None or series.empty:
            return np.full(n_points, fallback_value, dtype=float)
        return series.reindex(index).astype(float).to_numpy(dtype=float, copy=False)

    entry_mask = _align_bool(triggers.get("entry"))
    exit_mask = _align_bool(triggers.get("exit"))
    pyramid_add_mask = _align_bool(triggers.get("pyramid_add"))
    pyramid_reduce_mask = _align_bool(triggers.get("pyramid_reduce"))
    price_values = price_series.to_numpy(dtype=float, copy=False)
    atr_values = _align_float(atr_series)

    for idx in range(n_points):  # 本行作用: 遍历每个时间点
        timestamp = index[idx]  # 本行作用: 当前时间
        current_price = price_values[idx]  # 本行作用: 当前价格
        atr_value = atr_values[idx]  # 本行作用: 当期 ATR
        desired_position = position[idx - 1] if idx > 0 else 0.0  # 本行作用: 默认沿用上一时刻仓位
        reasons: List[str] = []  # 本行作用: 存储调整原因

        if entry_mask[idx]:  # 本行作用: 判断是否有建仓信号
            desired_position = base_target  # 本行作用: 使用基础仓位
            pyramid_level = 0  # 本行作用: 重置金字塔级数
            cooldown_counter = 0  # 本行作用: 重置冷却
            entry_price = current_price  # 本行作用: 记录建仓价格
            entry_time = timestamp  # 本行作用: 记录建仓时间
            peak_equity = current_price  # 本行作用: 初始化最高权益
            reasons.append("entry_signal")  # 本行作用: 记录原因

        if config.pyramid and entry_price is not None:  # 本行作用: 判断是否启用金字塔加减仓
            pyramid = config.pyramid  # 本行作用: 获取金字塔配置
            if cooldown_counter > 0:  # 本行作用: 判断冷却期
                cooldown_counter -= 1  # 本行作用: 冷却计数减一
            else:
                if pyramid.mode == "add" and pyramid_add_mask[idx]:  # 本行作用: 判断加仓信号
                    if pyramid_level < pyramid.max_step:  # 本行作用: 检查是否未超最大级数
                        desired_position = min(1.0, desired_position + pyramid.step)  # 本行作用: 增加仓位并限制在 1 以内
                        pyramid_level += 1  # 本行作用: 增加金字塔级数
                        cooldown_counter = pyramid.cooldown  # 本行作用: 设置冷却期
                        reasons.append(f"pyramid_add_level_{pyramid_level}")  # 本行作用: 记录原因
                if pyramid.mode == "reduce" and pyramid_reduce_mask[idx]:  # 本行作用: 判断减仓信号
                    if pyramid_level > 0:  # 本行作用: 确保存在可减的级数
                        desired_position = max(0.0, desired_position - pyramid.step)  # 本行作用: 减少仓位并限制在 0 以上
                        pyramid_level -= 1  # 本行作用: 减少金字塔级数
                        cooldown_counter = pyramid.cooldown  # 本行作用: 设置冷却期
                        reasons.append(f"pyramid_reduce_level_{pyramid_level}")  # 本行作用: 记录原因

        if config.risk and entry_price is not None:  # 本行作用: 判断是否启用风险控制
            risk = config.risk  # 本行作用: 获取风控配置
            if not np.isnan(atr_value) and risk.atr_multiplier > 0:  # 本行作用: ATR 风险预算
                atr_stop = entry_price - risk.atr_multiplier * atr_value  # 本行作用: 计算 ATR 止损价
                if current_price <= atr_stop:  # 本行作用: 判断价格是否触及 ATR 止损
                    desired_position = 0.0  # 本行作用: 清仓
                    reasons.append("atr_budget_stop")  # 本行作用: 记录原因
            if peak_equity is not None:
                peak_equity = max(peak_equity, current_price)  # 本行作用: 更新最高权益
                drawdown = (current_price - peak_equity) / peak_equity if peak_equity else 0.0  # 本行作用: 计算回撤
                if risk.max_drawdown < 0 and drawdown <= risk.max_drawdown:  # 本行作用: 判断是否触发最大回撤
                    desired_position = 0.0  # 本行作用: 清仓
                    reasons.append("max_drawdown_stop")  # 本行作用: 记录原因
            if entry_price is not None:
                pnl_ratio = (current_price - entry_price) / entry_price  # 本行作用: 计算盈亏比
                if risk.take_profit > 0 and pnl_ratio >= risk.take_profit:  # 本行作用: 判断是否触发止盈
                    desired_position = 0.0  # 本行作用: 清仓
                    reasons.append("take_profit")  # 本行作用: 记录原因
                if risk.max_drawdown < 0 and pnl_ratio <= risk.max_drawdown:  # 本行作用: 判断是否触发止损
                    desired_position = 0.0  # 本行作用: 清仓
                    reasons.append("stop_loss")  # 本行作用: 记录原因
            if entry_time is not None:  # 本行作用: 处理时间止盈止损
                elapsed = idx - index.get_loc(entry_time)  # 本行作用: 计算持仓时间
                if risk.time_stop > 0 and elapsed >= risk.time_stop:  # 本行作用: 时间止损
                    desired_position = 0.0  # 本行作用: 清仓
                    reasons.append("time_stop")  # 本行作用: 记录原因
                if risk.time_take > 0 and elapsed >= risk.time_take and pnl_ratio > 0:  # 本行作用: 时间止盈
                    desired_position = 0.0  # 本行作用: 清仓
                    reasons.append("time_take")  # 本行作用: 记录原因

        if exit_mask[idx]:  # 本行作用: 判断强制平仓信号
            desired_position = 0.0  # 本行作用: 清仓
            pyramid_level = 0  # 本行作用: 重置金字塔级数
            reasons.append("exit_signal")  # 本行作用: 记录原因

        if idx > 0 and desired_position == position[idx - 1]:  # 本行作用: 判断仓位是否变化
            position[idx] = position[idx - 1]  # 本行作用: 无变化则平移上一时刻仓位
            continue  # 本行作用: 跳过日志记录

        position[idx] = desired_position  # 本行作用: 写入目标仓位
        if desired_position <= 0.0:  # 本行作用: 如果仓位降为 0 则重置入场状态
            entry_price = None
            entry_time = None
            peak_equity = None
            pyramid_level = 0
            cooldown_counter = 0
        reasons_text = ",".join(reasons) if reasons else "no_change"  # 本行作用: 生成原因文本
        LOGGER.info(
            "仓位调整: 时间=%s 仓位=%.4f 触发=%s 冷却剩余=%s 金字塔级数=%s",
            timestamp,
            desired_position,
            reasons_text,
            cooldown_counter,
            pyramid_level,
        )  # 本行作用: 记录仓位调整日志

    return pd.Series(position, index=index, name="target_position")  # 本行作用: 返回目标仓位序列
