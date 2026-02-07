# 整体运行逻辑: 定义策略接口、约束与注册器，确保策略仅负责信号生成而不直接进行仓位操作
from __future__ import annotations  # 本行作用: 启用前向引用以便类型提示引用自身

import logging  # 本行作用: 引入 logging 以输出调试信息
from dataclasses import dataclass  # 本行作用: 引入 dataclass 简化数据结构
from typing import Any, Dict, Protocol  # 本行作用: 引入类型提示构建接口


class Strategy(Protocol):
    """函数作用+运行流程: 定义策略接口，约束策略函数的输入输出结构"""

    def __call__(
        self,
        market_data,
        params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """函数作用+运行流程: 接受行情数据与参数字典，返回信号字典，不得执行交易操作"""
        ...


@dataclass
class StrategyInfo:
    """函数作用+运行流程: 描述策略的基本信息与实现函数"""

    name: str  # 本行作用: 策略名称标识
    executor: Strategy  # 本行作用: 策略实现的可调用对象
    description: str  # 本行作用: 策略用途说明


class StrategyRegistry:
    """函数作用+运行流程: 维护策略名称到实现的映射，提供注册与查找能力"""

    def __init__(self) -> None:
        self._strategies: Dict[str, StrategyInfo] = {}  # 本行作用: 初始化策略字典
        self.logger = logging.getLogger("strategy_registry")  # 本行作用: 获取日志记录器

    def register(self, name: str, executor: Strategy, description: str) -> None:
        """函数作用+运行流程: 注册策略实现并确保名称唯一"""
        normalized = name.lower()  # 本行作用: 将策略名称标准化为小写
        if normalized in self._strategies:  # 本行作用: 检查是否重复注册
            raise ValueError(f"策略名称重复注册: {name}")  # 本行作用: 抛出异常提示
        self._strategies[normalized] = StrategyInfo(name=normalized, executor=executor, description=description)  # 本行作用: 保存策略信息
        self.logger.debug("策略注册成功: %s", normalized)  # 本行作用: 输出调试信息

    def get(self, name: str) -> StrategyInfo:
        """函数作用+运行流程: 根据名称查找策略实现"""
        normalized = name.lower()  # 本行作用: 标准化策略名称
        if normalized not in self._strategies:  # 本行作用: 检查策略是否存在
            raise KeyError(f"未找到策略: {name}")  # 本行作用: 抛出异常提示
        return self._strategies[normalized]  # 本行作用: 返回策略信息


strategy_registry = StrategyRegistry()  # 本行作用: 创建全局策略注册器实例


def validate_strategy_output(output: Dict[str, Any]) -> None:
    """函数作用+运行流程: 校验策略返回结构，必须包含 buy_signal 与 sell_signal"""
    if "buy_signal" not in output or "sell_signal" not in output:  # 本行作用: 检查必要键是否存在
        raise ValueError("策略输出必须包含 buy_signal 与 sell_signal 字段")  # 本行作用: 抛出异常提醒
    # 本行作用: 约束策略仅返回信号信息，不允许在策略中直接操作仓位或资金
