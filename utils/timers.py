# 整体运行逻辑: 提供统一的 CPU 与 GPU 计时工具，支持上下文管理并汇总各阶段耗时数据
import time  # 本行作用: 引入 time 模块以获取高精度计时函数
from contextlib import ContextDecorator  # 本行作用: 引入 ContextDecorator 以便实现上下文管理器
from typing import Any, Dict, List, Optional  # 本行作用: 引入类型提示定义记录结构

try:  # 本行作用: 尝试引入 PyCUDA 以启用 GPU 计时
    import pycuda.autoinit as _pycuda_autoinit  # type: ignore  # 本行作用: 自动初始化 CUDA 上下文，仅用于副作用
    import pycuda.driver as cuda  # 本行作用: 引入 CUDA 驱动接口
    CUDA_AVAILABLE = True  # 本行作用: 标记 GPU 计时可用
    CUDA_INIT_ERROR = ""  # 本行作用: 初始化 GPU 错误信息为空
except Exception as exc:  # 本行作用: 捕获导入失败
    cuda = None  # type: ignore  # 本行作用: 将 cuda 设为 None 以避免类型错误
    CUDA_AVAILABLE = False  # 本行作用: 标记 GPU 计时不可用
    CUDA_INIT_ERROR = str(exc)  # 本行作用: 保存失败原因


class TimingContext(ContextDecorator):
    """函数作用+运行流程: 通过 with 上下文记录 CPU/GPU 耗时并回传给 TimingManager"""

    def __init__(self, manager: "TimingManager", section: str, use_cuda: bool) -> None:
        """函数作用+运行流程: 缓存上下文所需的管理器、区段名称与 GPU 选择标记"""
        self._manager = manager  # 本行作用: 保存计时管理器引用
        self._section = section  # 本行作用: 保存当前计时段名称
        self._use_cuda = use_cuda and manager.cuda_available  # 本行作用: 判断是否启用 GPU 计时
        self._cpu_start: Optional[float] = None  # 本行作用: 初始化 CPU 起始时间
        self._cuda_start: Any = None  # 本行作用: 初始化 CUDA 起始事件
        self._cuda_end: Any = None  # 本行作用: 初始化 CUDA 结束事件

    def __enter__(self) -> "TimingContext":
        """函数作用+运行流程: 记录 CPU/GPU 起始时间并返回上下文对象"""
        self._cpu_start = time.perf_counter()  # 本行作用: 记录 CPU 起始时间
        if self._use_cuda:  # 本行作用: 判断是否需要记录 GPU 时间
            try:  # 本行作用: 捕获可能的 CUDA 错误
                self._cuda_start = cuda.Event()  # 本行作用: 创建 CUDA 起始事件
                self._cuda_end = cuda.Event()  # 本行作用: 创建 CUDA 结束事件
                self._cuda_start.record()  # 本行作用: 记录起始事件
            except Exception as exc:  # 本行作用: 捕获 CUDA 创建失败
                self._manager.register_cuda_failure(str(exc))  # 本行作用: 通知管理器记录失败原因
                self._use_cuda = False  # 本行作用: 禁用本段 GPU 计时
        return self  # 本行作用: 返回自身供 with 使用

    def __exit__(self, exc_type, exc, tb) -> None:
        """函数作用+运行流程: 结束计时、计算耗时并提交给管理器"""
        cpu_end = time.perf_counter()  # 本行作用: 获取 CPU 结束时间
        cpu_elapsed = cpu_end - (self._cpu_start or cpu_end)  # 本行作用: 计算 CPU 耗时
        gpu_elapsed: Optional[float] = None  # 本行作用: 初始化 GPU 耗时
        if self._use_cuda and self._cuda_start and self._cuda_end:  # 本行作用: 判断是否需要计算 GPU 耗时
            try:  # 本行作用: 捕获 CUDA 同步过程中的异常
                self._cuda_end.record()  # 本行作用: 记录结束事件
                self._cuda_end.synchronize()  # 本行作用: 等待 CUDA 结束事件完成
                gpu_elapsed = self._cuda_start.time_till(self._cuda_end) / 1000.0  # 本行作用: 计算 GPU 耗时并转换为秒
            except Exception as exc_sync:  # 本行作用: 捕获 CUDA 同步失败
                self._manager.register_cuda_failure(str(exc_sync))  # 本行作用: 通知管理器记录失败原因
                gpu_elapsed = None  # 本行作用: 将 GPU 耗时标记为空
        self._manager.record_section(self._section, cpu_elapsed, gpu_elapsed)  # 本行作用: 将计时结果提交给管理器
        return False  # 本行作用: 允许异常继续向上抛出


class TimingManager:
    """函数作用+运行流程: 管理所有计时上下文，汇总 CPU/GPU 耗时信息并提供导出接口"""

    def __init__(self) -> None:
        """函数作用+运行流程: 初始化计时管理器状态、记录 GPU 可用性与失败原因列表"""
        self.cuda_available = CUDA_AVAILABLE  # 本行作用: 记录 GPU 计时是否可用
        self.cuda_failure_reasons: List[str] = []  # 本行作用: 初始化 GPU 失败原因列表
        if CUDA_INIT_ERROR:  # 本行作用: 判断初始化是否失败
            self.cuda_failure_reasons.append(CUDA_INIT_ERROR)  # 本行作用: 记录初始化失败原因
        self.records: List[Dict[str, Any]] = []  # 本行作用: 存储逐段计时记录
        self.summary: Dict[str, Dict[str, float]] = {}  # 本行作用: 汇总各段耗时

    def time_section(self, section: str, prefer_cuda: bool) -> TimingContext:
        """函数作用+运行流程: 创建计时上下文，供 with 使用"""
        return TimingContext(manager=self, section=section, use_cuda=prefer_cuda)  # 本行作用: 返回计时上下文对象

    def record_section(self, section: str, cpu_elapsed: float, gpu_elapsed: Optional[float]) -> None:
        """函数作用+运行流程: 接收上下文回传的耗时数据，累加到记录和汇总中"""
        self.records.append({"section": section, "cpu": cpu_elapsed, "gpu": gpu_elapsed})  # 本行作用: 保存原始记录
        summary_bucket = self.summary.setdefault(section, {"cpu": 0.0, "gpu": 0.0, "count": 0.0})  # 本行作用: 获取或创建汇总桶
        summary_bucket["cpu"] += cpu_elapsed  # 本行作用: 累加 CPU 耗时
        if gpu_elapsed is not None:  # 本行作用: 判断是否存在 GPU 耗时
            summary_bucket["gpu"] += gpu_elapsed  # 本行作用: 累加 GPU 耗时
        summary_bucket["count"] += 1.0  # 本行作用: 增加计数

    def register_cuda_failure(self, reason: str) -> None:
        """函数作用+运行流程: 记录 GPU 计时失败原因并标记后续需要小心使用"""
        self.cuda_available = False  # 本行作用: 标记 GPU 计时不可用
        self.cuda_failure_reasons.append(reason)  # 本行作用: 保存失败原因

    def export_summary(self) -> Dict[str, Any]:
        """函数作用+运行流程: 导出适用于日志的耗时汇总字典"""
        return {  # 本行作用: 构建导出字典
            "records": self.records,  # 本行作用: 包含原始记录
            "summary": self.summary,  # 本行作用: 包含汇总数据
            "cuda_available": self.cuda_available,  # 本行作用: 标记 GPU 计时最终可用性
            "cuda_failures": self.cuda_failure_reasons,  # 本行作用: 输出 GPU 失败原因列表
        }  # 本行作用: 返回构建好的字典
