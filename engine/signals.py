# 整体运行逻辑: 将不同指标计算结果整理为标准化信号字段，方便策略规则进行组合使用
from typing import Dict, Any  # 本行作用: 引入类型提示描述通用字典结构

import pandas as pd  # 本行作用: 引入 pandas 用于处理时间序列数据


def standardize_signals(indicator_outputs: Dict[str, Any]) -> Dict[str, pd.Series]:
    """函数作用+运行流程: 将各指标结果映射为统一命名的信号字段并对齐索引"""
    standardized: Dict[str, pd.Series] = {}  # 本行作用: 初始化标准信号字典
    base_index = None  # 本行作用: 初始化索引基准

    def _assign(name: str, series: pd.Series) -> None:
        nonlocal base_index
        aligned = series if base_index is None else series.reindex(base_index)
        if base_index is None:
            base_index = aligned.index
        standardized[name] = aligned

    def _dispatch(name: str, value: Any) -> None:
        if isinstance(value, pd.Series):
            _assign(name, value)
        elif isinstance(value, pd.DataFrame):
            if value.shape[1] == 1:
                _assign(name, value.iloc[:, 0])
            else:
                for column in value.columns:
                    _assign(f"{name}.{column}", value[column])

    for indicator_name, outputs in indicator_outputs.items():
        if isinstance(outputs, dict):
            for field_name, value in outputs.items():
                _dispatch(f"{indicator_name}.{field_name}", value)
        else:
            _dispatch(indicator_name, outputs)

    return standardized  # 本行作用: 返回标准化信号字典
