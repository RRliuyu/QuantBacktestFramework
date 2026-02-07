# 整体运行逻辑: 统一数值与时间数据类型的配置，确保根据 CLI 参数在日志中记录精度决策
import logging  # 本行作用: 引入 logging 以便输出精度相关日志
from typing import Any, Dict  # 本行作用: 引入类型提示声明返回结构

import numpy as np  # 本行作用: 引入 numpy 以提供 CPU 数值类型

try:  # 本行作用: 尝试引入 CuPy 以提供 GPU 数值类型
    import cupy as cp  # 本行作用: 引入 CuPy
    CUPY_AVAILABLE = True  # 本行作用: 标记 CuPy 可用
except Exception:  # 本行作用: 捕获导入异常
    cp = None  # type: ignore  # 本行作用: 将 cp 置为 None 防止引用错误
    CUPY_AVAILABLE = False  # 本行作用: 标记 CuPy 不可用


def configure_float_dtype(fp64_flag: str, logger: logging.Logger) -> Dict[str, Any]:
    """函数作用+运行流程: 根据 CLI 的 fp64 标记统一选择 float32 或 float64 并记录日志"""
    if fp64_flag is None:  # 本行作用: 校验参数是否提供
        raise ValueError("缺少 --fp64 或相关配置，请查看 --help")  # 本行作用: 报告缺失
    normalized = str(fp64_flag).strip().lower()  # 本行作用: 标准化输入字符串
    if normalized not in {"true", "false"}:  # 本行作用: 校验参数合法性
        raise ValueError(f"fp64 参数无效: {fp64_flag}，请使用 true/false")  # 本行作用: 提示合法取值
    use_fp64 = normalized == "true"  # 本行作用: 计算是否启用 FP64
    numpy_dtype = np.float64 if use_fp64 else np.float32  # 本行作用: 根据标记选择 numpy dtype
    cupy_dtype = None  # 本行作用: 初始化 CuPy dtype
    if CUPY_AVAILABLE:  # 本行作用: 判断是否可用 CuPy
        cupy_dtype = cp.float64 if use_fp64 else cp.float32  # 本行作用: 选择 CuPy dtype
    logger.info("浮点精度配置: use_fp64=%s, numpy_dtype=%s, cupy_available=%s", use_fp64, numpy_dtype, CUPY_AVAILABLE)  # 本行作用: 在日志中记录结果
    return {  # 本行作用: 返回统一的 dtype 配置
        "use_fp64": use_fp64,  # 本行作用: 返回是否使用 FP64
        "numpy": numpy_dtype,  # 本行作用: 返回 numpy dtype
        "cupy": cupy_dtype,  # 本行作用: 返回 CuPy dtype 或 None
    }  # 本行作用: 结束字典


def determine_datetime_dtype(time_unit: str, logger: logging.Logger) -> str:
    """函数作用+运行流程: 根据 CLI 提供的时间单位构造统一的 datetime64 dtype 并记录日志"""
    if not time_unit:  # 本行作用: 校验时间单位是否提供
        raise ValueError("缺少时间单位参数，请参考 --help 指定时间粒度")  # 本行作用: 报告缺失
    dtype = f"datetime64[{time_unit}]"  # 本行作用: 构造 numpy datetime64 类型字符串
    logger.info("时间数据类型配置: unit=%s, dtype=%s", time_unit, dtype)  # 本行作用: 在日志中记录配置
    return dtype  # 本行作用: 返回构造的 dtype
